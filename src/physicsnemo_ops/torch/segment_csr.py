# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Torch frontend for the CSR segment ops: ``segment_csr`` and ``gather_csr``.

``torch_scatter.segment_csr`` / ``gather_csr`` parity on axis 0: empty
segments are 0 for every reduction, every reduction is differentiable
(min / max through their extremum indices), and forward and backward are
both deterministic.

Read top-down: the public functions; the implementation tables (compiled
``backend`` and ``native`` torch code); then the three custom ops (sum /
mean / var, min / max, gather), each with its shape-inference, autograd and
vmap rules. ``torch/_dispatch.py`` describes how a public call reaches an
implementation.
"""

from __future__ import annotations

import math

from jaxtyping import Int, Num

import torch
from physicsnemo_ops import _C, _backend
from physicsnemo_ops._core.dispatch import Dispatch
from physicsnemo_ops.ops.scatter import MIN_OP_CODE
from physicsnemo_ops.ops.segment_csr import (
    CSR_OP_CODES,
    GATHER_CSR,
    MEAN_OP_CODE,
    SEGMENT_CSR,
    SUM_OP_CODE,
    VAR_OP_CODE,
)

from ._dispatch import call_op, contiguous_args
from ._spec import dtype_code, spec


def segment_csr(
    values: Num[torch.Tensor, "n_elements ..."],
    offsets: Int[torch.Tensor, " n_segments_plus_1"],
    *,
    reduce: str = "sum",
    ddof: int = 0,
    return_indices: bool = False,
) -> (
    Num[torch.Tensor, "n_segments ..."]
    | tuple[Num[torch.Tensor, "n_segments ..."], Int[torch.Tensor, "n_segments ..."]]
):
    """
    Reduce contiguous row ranges of ``values`` (``torch_scatter.segment_csr``).

    ``out[s] = reduce(values[offsets[s]:offsets[s + 1]])``; empty segments
    are 0. Deterministic and differentiable for every reduction.

    Parameters
    ----------
    values : Num[torch.Tensor, "n_elements ..."]
        Rows to reduce, sorted by segment. Trailing dimensions fold into a
        feature axis.
    offsets : Int[torch.Tensor, " n_segments_plus_1"]
        Monotone CSR pointer: segment ``s`` owns rows
        ``offsets[s]:offsets[s + 1]``.
    reduce : str, optional
        ``"sum"``, ``"mean"``, ``"var"``, ``"min"`` or ``"max"``. Mean and
        var need a floating dtype; min and max need f32/f64/i32/i64.
    ddof : int, optional
        Delta degrees of freedom of ``"var"``: 0 (population, default) or 1.
        Segments with ``n - ddof <= 0`` give 0.
    return_indices : bool, optional
        With ``"min"`` / ``"max"``, also return the int32 row index of each
        extremum (lowest index on ties, -1 for empty segments).

    Returns
    -------
    Num[torch.Tensor, "n_segments ..."] or tuple
        The reduced rows, of shape ``(S, *values.shape[1:])``; with
        ``return_indices``, ``(out, indices)``.

    Notes
    -----
    The gradient of ``"min"`` / ``"max"`` goes to the returned index alone.
    """
    SEGMENT_CSR.validate(spec(values), spec(offsets), reduce, ddof, return_indices)
    op_code = CSR_OP_CODES[reduce]
    if reduce in ("min", "max"):
        out, arg = call_op(
            csr_extremum_impls, _segment_csr_extremum_op, contiguous_args, values, offsets, op_code
        )
        return (out, arg) if return_indices else out
    total: torch.Tensor = call_op(
        csr_impls, _segment_csr_op, contiguous_args, values, offsets, op_code, ddof
    )
    return total


def gather_csr(
    values: Num[torch.Tensor, "n_segments ..."],
    offsets: Int[torch.Tensor, " n_segments_plus_1"],
    num_rows: int | None = None,
) -> Num[torch.Tensor, "n_elements ..."]:
    """
    Give every row of each CSR segment that segment's row of ``values``.

    ``out[offsets[s]:offsets[s+1], ...] = values[s, ...]`` — the transpose
    of ``segment_csr(reduce="sum")``, whose deterministic reduction is this op's
    backward. Use it in place of ``values.index_select(0, batch)`` or
    ``values[batch]`` with a sorted ``batch`` (per-graph features to nodes):
    under ``torch.use_deterministic_algorithms(True)`` their backward
    accumulates every row of a segment serially, which is slow for large
    segments.

    Parameters
    ----------
    values : Num[torch.Tensor, "n_segments ..."]
        One row per segment; trailing dimensions are features.
    offsets : Int[torch.Tensor, " n_segments_plus_1"]
        Monotone int32/int64 CSR pointer with ``offsets[0] == 0``, on the
        device of ``values`` (``torch_geometric``'s ``Batch.ptr``).
    num_rows : int, optional
        ``offsets[-1]``, the number of output rows. Pass it when known (for
        example the node count) to avoid a device-to-host sync.

    Returns
    -------
    Num[torch.Tensor, "n_elements ..."]
        Rows of shape ``(num_rows, *values.shape[1:])``.

    Raises
    ------
    TypeError
        If ``offsets`` is not int32/int64.
    ValueError
        If shapes or devices are inconsistent.

    Notes
    -----
    Differentiable to any order (the backward is ``segment_csr(reduce="sum")``, whose
    backward is this op). Gradients need a float dtype.
    """
    GATHER_CSR.validate(spec(values), spec(offsets), num_rows)
    if num_rows is None:
        num_rows = int(offsets[-1])
        if num_rows < 0:
            raise ValueError("gather_csr: offsets[-1] is out of range (negative)")
    out: torch.Tensor = _gather_csr_op(values, offsets, num_rows)
    return out


def _out_shape(values: torch.Tensor, offsets: torch.Tensor, op_code: int) -> tuple[int, ...]:
    """
    Return the output shape of one CSR reduction.

    Parameters
    ----------
    values : torch.Tensor
        Rows to reduce, shape ``(E, ...)``.
    offsets : torch.Tensor
        CSR segment pointer of length ``S + 1``.
    op_code : int
        Reduction selector.

    Returns
    -------
    tuple of int
        ``(S, *values.shape[1:])``.
    """
    shape: tuple[int, ...] = SEGMENT_CSR.abstract_eval(
        tuple(values.shape), dtype_code(values.dtype), offsets.shape[0] - 1
    )[0]
    return shape


# CPU dtypes routed to the backend; other dtypes use the native path.
_CPU_SUM_DTYPES = (torch.float32, torch.float64, torch.int32, torch.int64)  # and min/max


_CPU_STAT_DTYPES = (torch.float32, torch.float64)


csr_impls = Dispatch("segment_csr")


csr_extremum_impls = Dispatch("segment_csr_extremum")


def _backend_supports(values: torch.Tensor, offsets: torch.Tensor, op_code: int, *_: int) -> bool:
    """
    Report whether the backend serves a call.

    Parameters
    ----------
    values : torch.Tensor
        Rows to reduce.
    offsets : torch.Tensor
        CSR segment pointer.
    op_code : int
        Reduction selector.
    *_ : int
        ``ddof`` (sum/mean/var only).

    Returns
    -------
    bool
        Whether the call dispatches to the backend; otherwise it falls back to
        the native path.
    """
    cpu_dtypes = _CPU_STAT_DTYPES if op_code in (MEAN_OP_CODE, VAR_OP_CODE) else _CPU_SUM_DTYPES
    return _backend.enabled() and (values.is_cuda or values.dtype in cpu_dtypes)


def _backend_launch(
    values: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
    op_code: int,
    ddof: int,
    arg: torch.Tensor | None,
) -> None:
    """
    Call the backend CSR forward reduction (CUDA or CPU).

    Parameters
    ----------
    values : torch.Tensor
        Contiguous rows to reduce, shape ``(E, ...)``.
    offsets : torch.Tensor
        Contiguous CSR segment pointer of length ``S + 1``.
    out : torch.Tensor
        Output of shape ``(S, *values.shape[1:])``.
    op_code : int
        Reduction selector.
    ddof : int
        Delta degrees of freedom (var only).
    arg : torch.Tensor or None
        Int32 extremum-index output (min/max only).
    """
    args = (
        out.data_ptr(),
        values.data_ptr(),
        offsets.data_ptr(),
        values.shape[0],
        math.prod(values.shape[1:]),
        offsets.shape[0] - 1,
        int(dtype_code(values.dtype)),
        int(dtype_code(offsets.dtype)),
        op_code,
        ddof,
    )
    arg_ptr = arg.data_ptr() if arg is not None else 0
    if values.is_cuda:
        stream = torch.cuda.current_stream(values.device).cuda_stream
        _C.segment_reduce_csr_fwd(*args, stream, arg_ptr, values.device.index)
    elif arg is not None:
        _C.segment_reduce_csr_fwd_cpu(*args, arg_ptr)
    else:
        _C.segment_reduce_csr_fwd_cpu(*args)


@csr_impls.register("backend", priority=30, supports=_backend_supports)
def _backend_arith(
    values: torch.Tensor, offsets: torch.Tensor, op_code: int, ddof: int
) -> torch.Tensor:
    """
    Run the backend sum/mean/var reduction.

    Parameters
    ----------
    values : torch.Tensor
        Contiguous rows to reduce, shape ``(E, ...)``.
    offsets : torch.Tensor
        Contiguous CSR segment pointer of length ``S + 1``.
    op_code : int
        ``SUM_OP_CODE``, ``MEAN_OP_CODE``, or ``VAR_OP_CODE``.
    ddof : int
        Delta degrees of freedom (var only).

    Returns
    -------
    torch.Tensor
        Per-segment reduction of shape ``(S, *values.shape[1:])``.
    """
    out = values.new_empty(_out_shape(values, offsets, op_code))
    _backend_launch(values, offsets, out, op_code, ddof, None)
    return out


@csr_impls.register("native", priority=10, inline=True)
def _native_arith(
    values: torch.Tensor, offsets: torch.Tensor, op_code: int, ddof: int
) -> torch.Tensor:
    """
    Reduce with float64 segment sums (integer sums: exact ``index_add``).

    Parameters
    ----------
    values : torch.Tensor
        Rows to reduce, shape ``(E, ...)``.
    offsets : torch.Tensor
        CSR segment pointer of length ``S + 1``.
    op_code : int
        ``SUM_OP_CODE``, ``MEAN_OP_CODE``, or ``VAR_OP_CODE``.
    ddof : int
        Delta degrees of freedom (var only).

    Returns
    -------
    torch.Tensor
        Per-segment reduction; empty segments (and var with ``n <= ddof``)
        are 0.
    """
    if not values.is_floating_point():  # integer sum: exact in any order
        ids = _segment_ids(offsets, values.shape[0])
        base = values.new_zeros(_out_shape(values, offsets, op_code), dtype=torch.int64)
        return base.index_add(0, ids, values.long()).to(values.dtype)
    total = _sum64(values, offsets)
    if op_code == SUM_OP_CODE:
        return total.to(values.dtype)
    n = _counts_view(offsets, values.ndim).double()
    mean = total / n.clamp(min=1)
    if op_code == MEAN_OP_CODE:
        return mean.to(values.dtype)
    # var: torch_scatter's mean(x^2) - mean(x)^2 form, scaled for ddof.
    squares = _sum64(values.double().square(), offsets)
    denom = n - ddof
    var = (squares - total * mean) / denom.clamp(min=1)
    return torch.where(denom > 0, var, 0.0).to(values.dtype)


@csr_extremum_impls.register("backend", priority=30, supports=_backend_supports)
def _backend_extremum(
    values: torch.Tensor, offsets: torch.Tensor, op_code: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run the backend min/max reduction.

    Parameters
    ----------
    values : torch.Tensor
        Contiguous rows to reduce, shape ``(E, ...)``.
    offsets : torch.Tensor
        Contiguous CSR segment pointer of length ``S + 1``.
    op_code : int
        ``MIN_OP_CODE`` or ``MAX_OP_CODE``.

    Returns
    -------
    out : torch.Tensor
        Per-segment extrema of shape ``(S, *values.shape[1:])``.
    arg : torch.Tensor
        Int32 element index of each extremum (lowest index on ties, -1 for
        empty segments).
    """
    shape = _out_shape(values, offsets, op_code)
    out = values.new_empty(shape)
    arg = torch.empty(shape, dtype=torch.int32, device=values.device)
    _backend_launch(values, offsets, out, op_code, 0, arg)
    return out, arg


def _extremum_by_ids(
    values: torch.Tensor,
    ids: torch.Tensor,
    num_rows: int,
    op_code: int,
    best: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Reduce rows by min / max and find the lowest row index of each extremum.

    The output is gathered from ``values`` at those indices, so autograd
    sends its gradient to that row alone.

    Parameters
    ----------
    values : torch.Tensor
        Rows to reduce.
    ids : torch.Tensor
        1-D int64 output row of each row of ``values``.
    num_rows : int
        Number of output rows.
    op_code : int
        ``MIN_OP_CODE`` or ``MAX_OP_CODE``.
    best : torch.Tensor or None, optional
        The extrema when already known (any value in rows without entries).

    Returns
    -------
    out : torch.Tensor
        The extrema (0 for rows without entries).
    arg : torch.Tensor
        The int32 row index of each extremum (-1 for rows without entries).
    """
    e = values.shape[0]
    shape = (num_rows, *values.shape[1:])
    if e == 0:  # every row is empty (and there is no row to gather)
        return values.new_zeros(shape), torch.full(
            shape, -1, dtype=torch.int32, device=values.device
        )
    ids = ids.view(-1, *([1] * (values.ndim - 1))).expand(values.shape)
    x = values.detach()
    if best is None:
        reduce = "amin" if op_code == MIN_OP_CODE else "amax"
        best = x.new_zeros(shape).scatter_reduce(0, ids, x, reduce, include_self=False)
    rows = torch.arange(e, device=values.device).view(ids.shape[:1] + (1,) * (values.ndim - 1))
    rows = rows.expand(values.shape)
    hit = torch.where(x == best.gather(0, ids), rows, e)
    arg = torch.full(shape, e, dtype=torch.int64, device=values.device)
    arg = arg.scatter_reduce(0, ids, hit, "amin", include_self=True)
    empty = arg == e  # row without entries (or NaN data: unspecified)
    out = torch.where(empty, 0, values.gather(0, arg.masked_fill(empty, 0)))
    return out, arg.masked_fill(empty, -1).int()


@csr_extremum_impls.register("native", priority=10, inline=True)
def _native_extremum(
    values: torch.Tensor, offsets: torch.Tensor, op_code: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute a min / max CSR reduction and its indices with torch ops.

    Parameters
    ----------
    values : torch.Tensor
        Rows to reduce.
    offsets : torch.Tensor
        CSR segment pointer.
    op_code : int
        ``MIN_OP_CODE`` or ``MAX_OP_CODE``.

    Returns
    -------
    out : torch.Tensor
        The extrema (0 for empty segments).
    arg : torch.Tensor
        The int32 row index of each extremum (-1 for empty segments).
    """
    ids = _segment_ids(offsets, values.shape[0])
    return _extremum_by_ids(values, ids, offsets.shape[0] - 1, op_code)


def _segment_ids(offsets: torch.Tensor, num_rows: int) -> torch.Tensor:
    """
    Expand a CSR pointer to one segment id per element row (no host sync).

    Parameters
    ----------
    offsets : torch.Tensor
        CSR segment pointer of length ``S + 1``.
    num_rows : int
        Element rows ``E`` (``offsets[S]``).

    Returns
    -------
    torch.Tensor
        Int64 ``(E,)`` segment ids.
    """
    segments = torch.arange(offsets.shape[0] - 1, device=offsets.device)
    return torch.repeat_interleave(segments, offsets.diff(), output_size=num_rows)


def _sum64(values: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """
    Sum each segment in float64, deterministically (``torch.segment_reduce``).

    Parameters
    ----------
    values : torch.Tensor
        Float rows, shape ``(E, ...)``.
    offsets : torch.Tensor
        CSR segment pointer.

    Returns
    -------
    torch.Tensor
        Float64 per-segment sums (0 for empty segments).
    """
    return torch.segment_reduce(
        values.double(), "sum", offsets=offsets, axis=0, unsafe=True, initial=0
    )


def _counts_view(offsets: torch.Tensor, ndim: int) -> torch.Tensor:
    """
    Return per-segment lengths shaped to broadcast over feature axes.

    Parameters
    ----------
    offsets : torch.Tensor
        1-D CSR segment pointer of length ``S + 1``.
    ndim : int
        Rank of the tensor the counts must broadcast against.

    Returns
    -------
    torch.Tensor
        Segment lengths of shape ``(S, 1, ..., 1)``.
    """
    counts = offsets.diff()
    return counts.reshape((counts.shape[0],) + (1,) * (ndim - 1))


@torch.library.custom_op("physicsnemo_ops::segment_csr", mutates_args=(), device_types="cuda")
def _segment_csr_op(
    values: torch.Tensor, offsets: torch.Tensor, op_code: int, ddof: int
) -> torch.Tensor:
    """
    Reduce CSR segments with sum/mean/var (CUDA entry point).

    Parameters
    ----------
    values : torch.Tensor
        Rows to reduce, shape ``(E, ...)``.
    offsets : torch.Tensor
        1-D int32/int64 CSR segment pointer of length ``S + 1``.
    op_code : int
        ``SUM_OP_CODE``, ``MEAN_OP_CODE``, or ``VAR_OP_CODE``.
    ddof : int
        Delta degrees of freedom (var only).

    Returns
    -------
    torch.Tensor
        Per-segment reduction of shape ``(S, *values.shape[1:])``.
    """
    out: torch.Tensor = csr_impls(*contiguous_args(values, offsets, op_code, ddof))
    return out


@_segment_csr_op.register_kernel("cpu")
def _(values, offsets, op_code, ddof):
    """CPU kernel for ``physicsnemo_ops::segment_csr``."""
    return csr_impls(*contiguous_args(values, offsets, op_code, ddof))


@_segment_csr_op.register_fake
def _(values, offsets, op_code, ddof):
    """Fake-tensor shape inference rule for torch.compile."""
    return values.new_empty(_out_shape(values, offsets, op_code))


def _arith_setup_context(ctx, inputs, output) -> None:
    """
    Save the autograd state needed by ``_arith_backward``.

    Parameters
    ----------
    ctx : torch.autograd.function.FunctionCtx
        Autograd context to stash state on.
    inputs : tuple
        Forward inputs ``(values, offsets, op_code, ddof)``.
    output : torch.Tensor
        Forward output (unused).
    """
    values, offsets, op_code, ddof = inputs
    if op_code == VAR_OP_CODE:
        ctx.save_for_backward(offsets, values)
    else:
        ctx.save_for_backward(offsets)
    ctx.op_code = op_code
    ctx.ddof = ddof
    ctx.num_rows = values.shape[0]


def _arith_backward(ctx, grad_out):
    """
    Compute values gradients for sum/mean/var as composite ops.

    sum: broadcast ``grad_out`` back over each segment. mean: the same,
    scaled by ``1/n``. var: ``2 (x - mean) / (n - ddof) * grad_out``, using
    the (differentiable) mean op — so double backward works.

    Parameters
    ----------
    ctx : torch.autograd.function.FunctionCtx
        Context populated by ``_arith_setup_context``.
    grad_out : torch.Tensor
        Gradient of the loss with respect to the op's output.

    Returns
    -------
    tuple
        Gradients for ``(values, offsets, op_code, ddof)``; only ``values``
        receives one.
    """
    op_code = ctx.op_code
    if op_code == VAR_OP_CODE:
        offsets, values = ctx.saved_tensors
    else:
        (offsets,) = ctx.saved_tensors
    counts = offsets.diff()
    e = ctx.num_rows
    if op_code in (SUM_OP_CODE, MEAN_OP_CODE):
        if op_code == MEAN_OP_CODE:
            n = _counts_view(offsets, grad_out.ndim)
            grad_out = grad_out / n.clamp(min=1).to(grad_out.dtype)
        # Under create_graph, the broadcast op: its own backward is the
        # segment sum, so higher-order gradients stay deterministic. A
        # first-order backward repeats directly and skips the custom-op
        # dispatch.
        if torch.is_grad_enabled():
            grad = _gather_csr_op(grad_out, offsets, e)
        else:
            grad = torch.repeat_interleave(grad_out, counts, dim=0, output_size=e)
    else:  # VAR_OP_CODE
        mean = _segment_csr_op(values, offsets, MEAN_OP_CODE, 0)
        n = _counts_view(offsets, grad_out.ndim)
        denom = (n - ctx.ddof).to(grad_out.dtype)
        scaled = torch.where(
            denom > 0, grad_out * 2.0 / denom.clamp(min=1), torch.zeros_like(grad_out)
        )
        grad = torch.repeat_interleave(scaled, counts, dim=0, output_size=e) * (
            values - torch.repeat_interleave(mean, counts, dim=0, output_size=e)
        )
    return grad, None, None, None


_segment_csr_op.register_autograd(_arith_backward, setup_context=_arith_setup_context)


@_segment_csr_op.register_vmap
def _(info, in_dims, values, offsets, op_code, ddof):
    """Vmap rule: the batch dim rides along as a feature axis at position 1."""
    padded = tuple(in_dims) + (None,) * (4 - len(in_dims))
    values_dim, offsets_dim, _, _ = padded
    if offsets_dim is not None:
        raise NotImplementedError("vmap over offsets is not supported (vmap over values only)")
    if values_dim is None:
        return _segment_csr_op(values, offsets, op_code, ddof), None
    out = _segment_csr_op(values.movedim(values_dim, 1), offsets, op_code, ddof)
    return out, 1


@torch.library.custom_op(
    "physicsnemo_ops::segment_csr_extremum", mutates_args=(), device_types="cuda"
)
def _segment_csr_extremum_op(
    values: torch.Tensor, offsets: torch.Tensor, op_code: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Reduce CSR segments to extrema with indices (CUDA entry point).

    Parameters
    ----------
    values : torch.Tensor
        Rows to reduce, shape ``(E, ...)``.
    offsets : torch.Tensor
        1-D int32/int64 CSR segment pointer of length ``S + 1``.
    op_code : int
        ``MIN_OP_CODE`` or ``MAX_OP_CODE``.

    Returns
    -------
    out : torch.Tensor
        Per-segment extrema of shape ``(S, *values.shape[1:])``.
    arg : torch.Tensor
        Int32 extremum element indices (-1 for empty segments).
    """
    out, arg = csr_extremum_impls(*contiguous_args(values, offsets, op_code))
    return out, arg


@_segment_csr_extremum_op.register_kernel("cpu")
def _(values, offsets, op_code):
    """CPU kernel for ``physicsnemo_ops::segment_csr_extremum``."""
    return csr_extremum_impls(*contiguous_args(values, offsets, op_code))


@_segment_csr_extremum_op.register_fake
def _(values, offsets, op_code):
    """Fake-tensor shape inference rule for torch.compile."""
    (shape, _), (arg_shape, _) = SEGMENT_CSR.abstract_eval(
        tuple(values.shape), dtype_code(values.dtype), offsets.shape[0] - 1, True
    )
    return values.new_empty(shape), values.new_empty(arg_shape, dtype=torch.int32)


def _extremum_setup_context(ctx, inputs, output) -> None:
    """
    Save the autograd state needed by ``_extremum_backward``.

    Parameters
    ----------
    ctx : torch.autograd.function.FunctionCtx
        Autograd context to stash state on.
    inputs : tuple
        Forward inputs ``(values, offsets, op_code)``.
    output : tuple
        Forward outputs ``(out, arg)``; ``arg`` is the saved residual.
    """
    values, _, _ = inputs
    _, arg = output
    ctx.save_for_backward(arg)
    ctx.num_rows = values.shape[0]


def _extremum_backward(ctx, grad_out, grad_arg):
    """
    Scatter ``grad_out`` back to the extremum positions.

    Each output element has exactly one source row (the saved index), and
    sources never collide across segments — a deterministic, collision-free
    scatter.

    Parameters
    ----------
    ctx : torch.autograd.function.FunctionCtx
        Context populated by ``_extremum_setup_context``.
    grad_out : torch.Tensor
        Gradient of the loss with respect to the extrema.
    grad_arg : torch.Tensor or None
        Gradient for the integer index output (always None).

    Returns
    -------
    tuple
        Gradients for ``(values, offsets, op_code)``; only ``values``
        receives one.
    """
    del grad_arg
    (arg,) = ctx.saved_tensors
    grad = torch.zeros(
        (ctx.num_rows, *grad_out.shape[1:]), dtype=grad_out.dtype, device=grad_out.device
    )
    mask = arg >= 0
    # where, not a product: NaN * 0 would put an empty segment's cotangent in row 0.
    grad.scatter_add_(0, arg.clamp(min=0).to(torch.int64), torch.where(mask, grad_out, 0))
    return grad, None, None


_segment_csr_extremum_op.register_autograd(
    _extremum_backward, setup_context=_extremum_setup_context
)


@_segment_csr_extremum_op.register_vmap
def _(info, in_dims, values, offsets, op_code):
    """Vmap rule: the batch dim rides along as a feature axis at position 1."""
    padded = tuple(in_dims) + (None,) * (3 - len(in_dims))
    values_dim, offsets_dim, _ = padded
    if offsets_dim is not None:
        raise NotImplementedError("vmap over offsets is not supported (vmap over values only)")
    if values_dim is None:
        return _segment_csr_extremum_op(values, offsets, op_code), (None, None)
    out, arg = _segment_csr_extremum_op(values.movedim(values_dim, 1), offsets, op_code)
    return (out, arg), (1, 1)


@torch.library.custom_op("physicsnemo_ops::gather_csr", mutates_args=())
def _gather_csr_op(values: torch.Tensor, offsets: torch.Tensor, num_rows: int) -> torch.Tensor:
    """
    Repeat each segment's row over the segment (any device).

    Parameters
    ----------
    values : torch.Tensor
        One row per segment, shape ``(S, ...)``.
    offsets : torch.Tensor
        1-D int32/int64 CSR segment pointer of length ``S + 1``.
    num_rows : int
        ``offsets[-1]``, the number of output rows.

    Returns
    -------
    torch.Tensor
        Rows of shape ``(num_rows, *values.shape[1:])``.
    """
    return torch.repeat_interleave(values, offsets.diff(), dim=0, output_size=num_rows)


@_gather_csr_op.register_fake
def _(values, offsets, num_rows):
    """Fake-tensor shape inference rule for torch.compile."""
    shape, _ = GATHER_CSR.abstract_eval(tuple(values.shape), dtype_code(values.dtype), num_rows)
    return values.new_empty(shape)


def _gather_setup_context(ctx, inputs, output) -> None:
    """
    Save the CSR pointer for ``_gather_backward``.

    Parameters
    ----------
    ctx : torch.autograd.function.FunctionCtx
        Autograd context to stash state on.
    inputs : tuple
        Forward inputs ``(values, offsets, num_rows)``.
    output : torch.Tensor
        Forward output (unused).
    """
    _, offsets, _ = inputs
    ctx.save_for_backward(offsets)


def _gather_backward(ctx, grad_out):
    """
    Sum the row gradients of each segment with ``segment_csr(reduce="sum")``.

    The CSR reduction keeps the backward deterministic without the serialized
    accumulation that ``index_select``'s backward falls back to under
    ``torch.use_deterministic_algorithms``. CPU 16-bit gradients are cast to
    f32 for the reduction and cast back.

    Parameters
    ----------
    ctx : torch.autograd.function.FunctionCtx
        Context populated by ``_gather_setup_context``.
    grad_out : torch.Tensor
        Gradient of the loss with respect to the broadcast rows.

    Returns
    -------
    tuple
        Gradients for ``(values, offsets, num_rows)``; only ``values``
        receives one.
    """
    (offsets,) = ctx.saved_tensors
    if not grad_out.is_cuda and grad_out.dtype not in _CPU_SUM_DTYPES:
        grad = _segment_csr_op(grad_out.float(), offsets, SUM_OP_CODE, 0)
        return grad.to(grad_out.dtype), None, None
    return _segment_csr_op(grad_out, offsets, SUM_OP_CODE, 0), None, None


_gather_csr_op.register_autograd(_gather_backward, setup_context=_gather_setup_context)


@_gather_csr_op.register_vmap
def _(info, in_dims, values, offsets, num_rows):
    """Vmap rule: the batch dim rides along as a feature axis at position 1."""
    padded = tuple(in_dims) + (None,) * (3 - len(in_dims))
    values_dim, offsets_dim, _ = padded
    if offsets_dim is not None:
        raise NotImplementedError("vmap over offsets is not supported (vmap over values only)")
    if values_dim is None:
        return _gather_csr_op(values, offsets, num_rows), None
    out = _gather_csr_op(values.movedim(values_dim, 1), offsets, num_rows)
    return out, 1
