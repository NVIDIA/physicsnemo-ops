# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
Torch frontend for the unsorted-index ops: ``scatter``, ``gather_rows``, ``index_plan``.

``torch_scatter.scatter`` parity on axis 0: rows without entries are 0 and
every reduction is differentiable. Floating-point sums use the fastest
algorithm by default and a fixed-order one under
``physicsnemo_ops.use_deterministic_algorithms(True)`` or
``torch.use_deterministic_algorithms(True)``.

Read top-down: the public functions; then three groups, each with its
implementation table (compiled ``backend`` and ``native`` torch code) and
custom op:

* the fast sum (``scatter_sum``): its backward is a plain gather;
* the min / max forward (``scatter_extremum``): no gradient of its own, the
  public function gathers the extremum rows so autograd handles it;
* the fixed-order sum over an ``IndexPlan`` (``scatter_sum_ordered``) and
  the row gather, which are each other's backward.

``torch/_dispatch.py`` describes how a public call reaches an implementation.
"""

from __future__ import annotations

import math
import os

from jaxtyping import Int, Num

import torch
from physicsnemo_ops import _C, _backend
from physicsnemo_ops._core.dispatch import Dispatch
from physicsnemo_ops.ops.scatter import (
    GATHER_ROWS,
    INDEX_PLAN,
    MAX_OP_CODE,
    MIN_OP_CODE,
    SCATTER,
    IndexPlan,
)
from physicsnemo_ops.ops.segment_csr import SUM_OP_CODE

from ._dispatch import call_op, contiguous_args, deterministic, needs_dispatcher
from ._spec import dtype_code, spec
from .segment_csr import _CPU_SUM_DTYPES, _backend_arith, _extremum_by_ids, _native_arith


def scatter(
    values: Num[torch.Tensor, "n_elements ..."],
    index: Int[torch.Tensor, " n_elements"],
    num_rows: int,
    init: Num[torch.Tensor, "n_rows ..."] | None = None,
    plan: IndexPlan | None = None,
    *,
    reduce: str = "sum",
) -> Num[torch.Tensor, "n_rows ..."]:
    """
    Reduce the rows of ``values`` that share an index (``torch_scatter.scatter``).

    ``out[r] = reduce(values[e] for e with index[e] == r)``; rows without
    entries are 0. Differentiable for every reduction.

    Parameters
    ----------
    values : Num[torch.Tensor, "n_elements ..."]
        Rows to reduce. Trailing dimensions fold into a feature axis.
    index : Int[torch.Tensor, " n_elements"]
        Output row of each row of ``values``, in ``[0, num_rows)``, in any
        order.
    num_rows : int
        Number of output rows.
    init : Num[torch.Tensor, "n_rows ..."] or None, optional
        Start the reduction from this tensor: ``init + sum`` or
        ``min(init, rows)``. Rows without entries then keep ``init``. Not
        supported with ``"mean"``.
    plan : IndexPlan or None, optional
        ``index_plan(index, num_rows)``, to reuse the sort that the
        deterministic sum needs. Ignored otherwise.
    reduce : str, optional
        ``"sum"``, ``"mean"``, ``"min"`` or ``"max"``. Mean needs a floating
        dtype; min and max need f32/f64/i32/i64.

    Returns
    -------
    Num[torch.Tensor, "n_rows ..."]
        The reduced rows, of shape ``(num_rows, *values.shape[1:])``.

    Notes
    -----
    Floating-point ``"sum"`` / ``"mean"`` are not bitwise reproducible run to
    run by default (like ``index_add_``). Under
    ``physicsnemo_ops.use_deterministic_algorithms(True)`` or
    ``torch.use_deterministic_algorithms(True)`` they sum in a fixed order,
    which is slower. ``"min"`` / ``"max"`` are always reproducible; their
    gradient goes to the lowest-index extremum of each row.
    """
    plan_specs = (None, None) if plan is None else (spec(plan.perm), spec(plan.offsets))
    SCATTER.validate(
        spec(values),
        spec(index),
        num_rows,
        None if init is None else spec(init),
        *plan_specs,
        reduce,
    )
    _check_range("scatter", index, num_rows)
    if reduce in ("min", "max"):
        op_code = MIN_OP_CODE if reduce == "min" else MAX_OP_CODE
        return _scatter_extremum(values, index, num_rows, init, op_code)
    out: torch.Tensor
    if deterministic() and values.is_floating_point():
        if plan is None:
            plan = index_plan(index, num_rows)
        out = call_op(
            scatter_ordered_impls,
            _scatter_ordered_op,
            contiguous_args,
            values,
            index,
            plan.perm,
            plan.offsets,
        )
        if init is not None:
            out = init + out
    else:
        out = call_op(
            scatter_sum_impls, _scatter_sum_op, contiguous_args, values, index, num_rows, init
        )
    if reduce == "mean":
        out = out / _counts(index, num_rows, values.ndim).clamp(min=1).to(out.dtype)
    return out


def gather_rows(
    values: Num[torch.Tensor, "n_rows ..."],
    index: Int[torch.Tensor, " n_elements"],
    plan: IndexPlan | None = None,
) -> Num[torch.Tensor, "n_elements ..."]:
    """
    Gather rows: ``out[e] = values[index[e]]``.

    The same as ``values[index]``. Its gradient sums rows that share an
    index, like ``scatter(reduce="sum")``: fast by default, in a fixed order
    in deterministic mode.

    Parameters
    ----------
    values : Num[torch.Tensor, "n_rows ..."]
        Rows to gather from.
    index : Int[torch.Tensor, " n_elements"]
        Row of ``values`` each output row copies, in ``[0, n_rows)``.
    plan : IndexPlan or None, optional
        ``index_plan(index, values.shape[0])``, to reuse the sort that the
        deterministic gradient needs. Ignored otherwise.

    Returns
    -------
    Num[torch.Tensor, "n_elements ..."]
        The gathered rows, of shape ``(E, *values.shape[1:])``.
    """
    plan_specs = () if plan is None else (spec(plan.perm), spec(plan.offsets))
    GATHER_ROWS.validate(spec(values), spec(index), *plan_specs)
    _check_range("gather_rows", index, values.shape[0])
    if not deterministic():
        # index_select's backward (index_add_) avoids index_backward's atomic contention
        # on spatially local mesh/point-cloud indices.
        return values.index_select(0, index)
    if plan is None:
        plan = index_plan(index, values.shape[0])
    out: torch.Tensor = _gather_rows_op(values, index, plan.perm, plan.offsets)
    return out


def index_plan(index: Int[torch.Tensor, " n_elements"], num_rows: int) -> IndexPlan:
    """
    Build the sorted-index plan used by ``gather_rows`` / ``scatter``.

    Parameters
    ----------
    index : Int[torch.Tensor, " n_elements"]
        1-D int32/int64 row index with values in ``[0, num_rows)``
        (precondition; ``gather_rows`` / ``scatter`` check it only
        under ``PHYSICSNEMO_OPS_SYNC_DEBUG=1``).
    num_rows : int
        Number of target rows.

    Returns
    -------
    IndexPlan
        ``(perm, offsets)`` on the device of ``index``.

    Raises
    ------
    TypeError
        If ``index`` is not int32/int64.
    ValueError
        If ``index`` is not 1-D or ``num_rows`` is negative.
    """
    INDEX_PLAN.validate(spec(index), num_rows)
    perm = torch.argsort(index, stable=True)
    rows = torch.arange(num_rows + 1, device=index.device, dtype=index.dtype)
    offsets = torch.searchsorted(index[perm], rows).to(torch.int64)
    return IndexPlan(perm, offsets)


def _scatter_extremum(
    values: torch.Tensor,
    index: torch.Tensor,
    num_rows: int,
    init: torch.Tensor | None,
    op_code: int,
) -> torch.Tensor:
    """
    Reduce rows by min / max, with the gradient on the lowest-index extremum.

    Parameters
    ----------
    values : torch.Tensor
        Rows to reduce.
    index : torch.Tensor
        Output row of each row of ``values``.
    num_rows : int
        Number of output rows.
    init : torch.Tensor or None
        Tensor the reduction starts from.
    op_code : int
        ``MIN_OP_CODE`` or ``MAX_OP_CODE``.

    Returns
    -------
    torch.Tensor
        The extrema; rows without entries are 0, or ``init``.
    """
    # The forward-only op gives the extrema (the identity in empty rows).
    best = call_op(
        scatter_extremum_impls,
        _scatter_extremum_op,
        contiguous_args,
        values.detach(),
        index,
        num_rows,
        op_code,
    )
    combine = torch.minimum if op_code == MIN_OP_CODE else torch.maximum
    if torch.compiler.is_compiling() or needs_dispatcher(values, init):
        # Gather the extremum rows, so autograd and transforms see plain ops.
        out, arg = _extremum_by_ids(values, index.long(), num_rows, op_code, best)
        return out if init is None else combine(init, torch.where(arg >= 0, out, init))
    if init is not None:
        return combine(init, best)
    return torch.where(_counts(index, num_rows, values.ndim) > 0, best, 0)


def _counts(index: torch.Tensor, num_rows: int, ndim: int) -> torch.Tensor:
    """
    Count the entries of each output row.

    Parameters
    ----------
    index : torch.Tensor
        Output row of each entry.
    num_rows : int
        Number of output rows.
    ndim : int
        Rank of the tensor the counts must broadcast against.

    Returns
    -------
    torch.Tensor
        Counts as int64, of shape ``(num_rows, 1, ..., 1)``.
    """
    # index_add, not bincount: its output shape does not depend on the data.
    counts = torch.zeros(num_rows, dtype=torch.int64, device=index.device)
    counts = counts.index_add(0, index, torch.ones_like(index, dtype=torch.int64))
    return counts.view(-1, *([1] * (ndim - 1)))


def _out_shape(values: torch.Tensor, num_rows: int) -> tuple[int, ...]:
    """
    Return the output shape the op definition gives a call.

    Parameters
    ----------
    values : torch.Tensor
        Rows to reduce or gather.
    num_rows : int
        Number of output rows.

    Returns
    -------
    tuple of int
        ``(num_rows, *values.shape[1:])``.
    """
    shape: tuple[int, ...] = SCATTER.abstract_eval(
        tuple(values.shape), dtype_code(values.dtype), num_rows
    )[0]
    return shape


def _check_range(name: str, index: torch.Tensor, num_rows: int) -> None:
    """
    Check ``0 <= index < num_rows`` under ``PHYSICSNEMO_OPS_SYNC_DEBUG=1``.

    The check reads the index's extremes on the host (a device sync), so it
    runs only in sync-debug mode, and not while ``torch.compile`` traces.

    Parameters
    ----------
    name : str
        Public op name for messages.
    index : torch.Tensor
        Row index.
    num_rows : int
        Number of rows the index addresses.

    Raises
    ------
    ValueError
        If an index value lies outside ``[0, num_rows)`` (sync-debug only).
    """
    if not os.environ.get("PHYSICSNEMO_OPS_SYNC_DEBUG", "").startswith("1") or index.numel() == 0:
        return
    if torch.compiler.is_compiling():  # a host read would break the graph
        return
    lo, hi = (int(v) for v in torch.aminmax(index))
    if lo < 0 or hi >= num_rows:
        raise ValueError(
            f"{name}: index values must lie in [0, {num_rows}), got [{lo}, {hi}] "
            "(negative indices do not wrap)"
        )


# CPU dtypes routed to the backend; other dtypes use the native path.
_BACKEND_CPU_DTYPES = (torch.float32, torch.float64, torch.int32, torch.int64)


scatter_sum_impls = Dispatch("scatter_sum")


def _backend_serves_sum(
    values: torch.Tensor, index: torch.Tensor, num_rows: int, init: torch.Tensor | None
) -> bool:
    """
    Report whether the backend serves a fast-sum call.

    Parameters
    ----------
    values : torch.Tensor
        Rows to sum.
    index : torch.Tensor
        Output row of each row.
    num_rows : int
        Number of output rows.
    init : torch.Tensor or None
        Accumulation base.

    Returns
    -------
    bool
        Whether the call dispatches to the backend.
    """
    return _backend.enabled() and (values.is_cuda or values.dtype in _BACKEND_CPU_DTYPES)


@scatter_sum_impls.register("backend", priority=30, supports=_backend_serves_sum)
def _backend_sum(
    values: torch.Tensor,
    index: torch.Tensor,
    num_rows: int,
    init: torch.Tensor | None,
) -> torch.Tensor:
    """
    Run the backend's fast sum (CUDA or CPU).

    Parameters
    ----------
    values : torch.Tensor
        Contiguous rows to sum; trailing axes fold into a feature axis.
    index : torch.Tensor
        Contiguous 1-D int32/int64 target row per row of ``values``.
    num_rows : int
        Number of output rows.
    init : torch.Tensor or None
        Contiguous accumulation base of shape ``(num_rows, *values.shape[1:])``.

    Returns
    -------
    torch.Tensor
        Per-row sums of shape ``(num_rows, *values.shape[1:])``.
    """
    out = torch.empty(_out_shape(values, num_rows), dtype=values.dtype, device=values.device)
    n = values.shape[0]
    c = math.prod(values.shape[1:])  # feature width
    args = (
        out.data_ptr(),
        values.data_ptr(),
        index.data_ptr(),
        n,
        c,
        num_rows,
        int(dtype_code(values.dtype)),
        int(dtype_code(index.dtype)),
    )
    init_ptr = init.data_ptr() if init is not None else 0
    if values.is_cuda:
        stream = torch.cuda.current_stream(values.device).cuda_stream
        _C.segment_sum_fwd(*args, stream, init_ptr, values.device.index)
    else:
        _C.segment_sum_fwd_cpu(*args, init_ptr)
    return out


@scatter_sum_impls.register("native", priority=10, inline=True)
def _native_sum(
    values: torch.Tensor,
    index: torch.Tensor,
    num_rows: int,
    init: torch.Tensor | None,
) -> torch.Tensor:
    """
    Sum with ``index_add``.

    Parameters
    ----------
    values : torch.Tensor
        Rows to sum.
    index : torch.Tensor
        1-D int32/int64 target row per row of ``values``.
    num_rows : int
        Number of output rows.
    init : torch.Tensor or None
        Accumulation base of shape ``(num_rows, *values.shape[1:])``.

    Returns
    -------
    torch.Tensor
        Per-row sums of shape ``(num_rows, *values.shape[1:])``.
    """
    if values.dtype in (torch.float16, torch.bfloat16):  # accumulate in f32
        base = values.new_zeros(_out_shape(values, num_rows), dtype=torch.float32)
        if init is not None:
            base = base + init.float()
        return base.index_add(0, index, values.float()).to(values.dtype)
    base = values.new_zeros(_out_shape(values, num_rows)) if init is None else init
    return base.index_add(0, index, values)


@torch.library.custom_op("physicsnemo_ops::scatter_sum", mutates_args=(), device_types="cuda")
def _scatter_sum_op(
    values: torch.Tensor,
    index: torch.Tensor,
    num_rows: int,
    init: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Sum rows into rows (``physicsnemo_ops::scatter_sum`` CUDA entry point).

    Parameters
    ----------
    values : torch.Tensor
        Rows to sum; axis 0 is the reduced axis.
    index : torch.Tensor
        1-D int32/int64 target row per row of ``values``.
    num_rows : int
        Number of output rows.
    init : torch.Tensor or None, optional
        Optional accumulation base of shape ``(num_rows, *values.shape[1:])``.

    Returns
    -------
    torch.Tensor
        Per-row sums of shape ``(num_rows, *values.shape[1:])``.
    """
    out: torch.Tensor = scatter_sum_impls(*contiguous_args(values, index, num_rows, init))
    return out


@_scatter_sum_op.register_kernel("cpu")
def _(values, index, num_rows, init=None):
    """CPU kernel for ``physicsnemo_ops::scatter_sum``."""
    # Autograd/vmap registrations below are device-agnostic, so gradients and
    # transforms work on CPU too.
    return scatter_sum_impls(*contiguous_args(values, index, num_rows, init))


@_scatter_sum_op.register_fake
def _(values, index, num_rows, init=None):
    """Fake-tensor shape inference rule for torch.compile."""
    return values.new_empty(_out_shape(values, num_rows))


def _sum_setup_context(ctx, inputs, output) -> None:
    """
    Save the autograd state needed by ``_sum_backward``.

    Parameters
    ----------
    ctx : torch.autograd.function.FunctionCtx
        Autograd context to stash state on.
    inputs : tuple
        Forward inputs ``(values, index, num_rows, init)``.
    output : torch.Tensor
        Forward output (unused).
    """
    _, index, _, init = inputs
    ctx.save_for_backward(index)
    ctx.has_init = init is not None


def _sum_backward(ctx, grad_out):
    """
    Compute input gradients as a composite gather.

    The gather (``index_select``) is traceable AND differentiable, so double
    backward works. ``init`` contributes identically to the output, so its
    gradient is ``grad_out`` itself.

    Parameters
    ----------
    ctx : torch.autograd.function.FunctionCtx
        Context populated by ``_sum_setup_context``.
    grad_out : torch.Tensor
        Gradient of the loss with respect to the op's output.

    Returns
    -------
    tuple
        Gradients for ``(values, index, num_rows, init)``; only
        ``values`` (and ``init`` when it was passed) receive gradients.
    """
    (index,) = ctx.saved_tensors
    # Composite gather: traceable AND differentiable -> double backward works.
    # init contributes identically to out, so its gradient is grad_out itself.
    grad_init = grad_out if ctx.has_init else None
    return grad_out.index_select(0, index), None, None, grad_init


_scatter_sum_op.register_autograd(_sum_backward, setup_context=_sum_setup_context)


@_scatter_sum_op.register_vmap
def _(info, in_dims, values, index, num_rows, init=None):
    """Vmap rule: the batch dim rides along as a feature axis at position 1."""
    # in_dims has one entry per argument the caller actually passed.
    padded = tuple(in_dims) + (None,) * (4 - len(in_dims))
    data_dim, ids_dim, _, init_dim = padded
    if ids_dim is not None:
        raise NotImplementedError("vmap over index is not supported (vmap over values only)")
    if data_dim is None:
        if init_dim is not None:
            raise NotImplementedError("vmap over init alone is not supported")
        return _scatter_sum_op(values, index, num_rows, init), None
    # Batch dim rides along as a feature axis at position 1 (for init too,
    # whose layout must match the output's).
    if init is not None:
        if init_dim is None:
            raise NotImplementedError("vmap with unbatched init is not supported")
        init = init.movedim(init_dim, 1).contiguous()
    out = _scatter_sum_op(values.movedim(data_dim, 1), index, num_rows, init)
    return out, 1


scatter_extremum_impls = Dispatch("scatter_extremum")


@scatter_extremum_impls.register("backend", priority=30, supports=lambda *_: _backend.enabled())
def _backend_extremum(
    values: torch.Tensor, index: torch.Tensor, num_rows: int, op_code: int
) -> torch.Tensor:
    """
    Run the backend min / max reduction (CUDA or CPU).

    Parameters
    ----------
    values : torch.Tensor
        Contiguous rows to reduce.
    index : torch.Tensor
        Contiguous output row of each row of ``values``.
    num_rows : int
        Number of output rows.
    op_code : int
        ``MIN_OP_CODE`` or ``MAX_OP_CODE``.

    Returns
    -------
    torch.Tensor
        The extrema; rows without entries hold the reduction identity.
    """
    out = torch.empty(_out_shape(values, num_rows), dtype=values.dtype, device=values.device)
    args = (
        out.data_ptr(),
        values.data_ptr(),
        index.data_ptr(),
        values.shape[0],
        math.prod(values.shape[1:]),
        num_rows,
        int(dtype_code(values.dtype)),
        int(dtype_code(index.dtype)),
        op_code,
    )
    if values.is_cuda:
        stream = torch.cuda.current_stream(values.device).cuda_stream
        _C.segment_reduce_fwd(*args, stream, 0, values.device.index)
    else:
        _C.segment_reduce_fwd_cpu(*args, 0)
    return out


@scatter_extremum_impls.register("native", priority=10, inline=True)
def _native_extremum(
    values: torch.Tensor, index: torch.Tensor, num_rows: int, op_code: int
) -> torch.Tensor:
    """
    Reduce by min / max with ``scatter_reduce``.

    Parameters
    ----------
    values : torch.Tensor
        Rows to reduce.
    index : torch.Tensor
        Output row of each row of ``values``.
    num_rows : int
        Number of output rows.
    op_code : int
        ``MIN_OP_CODE`` or ``MAX_OP_CODE``.

    Returns
    -------
    torch.Tensor
        The extrema; rows without entries hold the reduction identity.
    """
    low = op_code == MIN_OP_CODE
    if values.is_floating_point():
        fill: float = math.inf if low else -math.inf
    else:
        info = torch.iinfo(values.dtype)
        fill = info.max if low else info.min
    base = values.new_full(_out_shape(values, num_rows), fill)
    ids = index.long().view(-1, *([1] * (values.ndim - 1))).expand(values.shape)
    return base.scatter_reduce(0, ids, values, "amin" if low else "amax", include_self=True)


@torch.library.custom_op("physicsnemo_ops::scatter_extremum", mutates_args=(), device_types="cuda")
def _scatter_extremum_op(
    values: torch.Tensor, index: torch.Tensor, num_rows: int, op_code: int
) -> torch.Tensor:
    """
    Reduce rows by min / max (``physicsnemo_ops::scatter_extremum`` CUDA entry point).

    Forward-only: ``scatter`` computes the gradient with a gather.

    Parameters
    ----------
    values : torch.Tensor
        Rows to reduce.
    index : torch.Tensor
        Output row of each row of ``values``.
    num_rows : int
        Number of output rows.
    op_code : int
        ``MIN_OP_CODE`` or ``MAX_OP_CODE``.

    Returns
    -------
    torch.Tensor
        The extrema; rows without entries hold the reduction identity.
    """
    out: torch.Tensor = scatter_extremum_impls(*contiguous_args(values, index, num_rows, op_code))
    return out


@_scatter_extremum_op.register_kernel("cpu")
def _(values, index, num_rows, op_code):
    """CPU kernel for ``physicsnemo_ops::scatter_extremum``."""
    return scatter_extremum_impls(*contiguous_args(values, index, num_rows, op_code))


@_scatter_extremum_op.register_fake
def _(values, index, num_rows, op_code):
    """Fake-tensor shape inference rule for torch.compile."""
    return values.new_empty(_out_shape(values, num_rows))


@_scatter_extremum_op.register_vmap
def _(info, in_dims, values, index, num_rows, op_code):
    """Vmap rule: the batch dim rides along as a feature axis at position 1."""
    if in_dims[1] is not None:
        raise NotImplementedError("vmap over index is not supported (vmap over values only)")
    if in_dims[0] is None:
        return _scatter_extremum_op(values, index, num_rows, op_code), None
    return _scatter_extremum_op(values.movedim(in_dims[0], 1), index, num_rows, op_code), 1


scatter_ordered_impls = Dispatch("scatter_sum_ordered")


@scatter_ordered_impls.register("backend", priority=30, supports=lambda *_: _backend.enabled())
def _backend_sum_by_plan(
    values: torch.Tensor, index: torch.Tensor, perm: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    """
    Sum rows grouped by the plan on the compiled backend.

    Parameters
    ----------
    values : torch.Tensor
        Rows ``(E, ...)`` in original (unsorted) order.
    index : torch.Tensor
        Row index (unused: the plan carries it).
    perm : torch.Tensor
        Plan permutation.
    offsets : torch.Tensor
        Plan CSR pointer.

    Returns
    -------
    torch.Tensor
        Per-row sums ``(len(offsets) - 1, ...)``.
    """
    if values.is_cuda:
        src = values.contiguous()
        rows = perm.to(torch.int64).contiguous()
        num_segments = offsets.shape[0] - 1
        out = values.new_empty(_out_shape(values, num_segments))
        _C.segment_sum_csr_indexed_fwd(
            out.data_ptr(),
            src.data_ptr(),
            rows.data_ptr(),
            offsets.data_ptr(),
            src.shape[0],
            rows.shape[0],
            math.prod(src.shape[1:]),
            num_segments,
            int(dtype_code(src.dtype)),
            int(dtype_code(offsets.dtype)),
            torch.cuda.current_stream(src.device).cuda_stream,
            src.device.index,
        )
        return out
    ordered = values.index_select(0, perm).contiguous()
    if ordered.dtype not in _CPU_SUM_DTYPES:  # 16-bit data on CPU: sum as float32
        upcast: torch.Tensor = _backend_arith(ordered.float(), offsets, SUM_OP_CODE, 0)
        return upcast.to(values.dtype)
    summed: torch.Tensor = _backend_arith(ordered, offsets, SUM_OP_CODE, 0)
    return summed


@scatter_ordered_impls.register("native", priority=10, inline=True)
def _native_sum_by_plan(
    values: torch.Tensor, index: torch.Tensor, perm: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    """
    Sum rows grouped by the plan: a permuted copy, then a CSR sum.

    Parameters
    ----------
    values : torch.Tensor
        Rows ``(E, ...)`` in original (unsorted) order.
    index : torch.Tensor
        Row index (unused: the plan carries it).
    perm : torch.Tensor
        Plan permutation.
    offsets : torch.Tensor
        Plan CSR pointer.

    Returns
    -------
    torch.Tensor
        Per-row sums ``(len(offsets) - 1, ...)``.
    """
    out: torch.Tensor = _native_arith(values.index_select(0, perm), offsets, SUM_OP_CODE, 0)
    return out


@torch.library.custom_op("physicsnemo_ops::scatter_sum_ordered", mutates_args=())
def _scatter_ordered_op(
    values: torch.Tensor, index: torch.Tensor, perm: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    """
    Sum rows of ``values`` sharing an index (any device).

    Parameters
    ----------
    values : torch.Tensor
        Rows ``(E, ...)``.
    index : torch.Tensor
        Row index ``(E,)`` (used by the backward).
    perm : torch.Tensor
        Plan permutation.
    offsets : torch.Tensor
        Plan CSR pointer of length ``num_rows + 1``.

    Returns
    -------
    torch.Tensor
        Per-row sums ``(num_rows, ...)``; rows without entries are 0.
    """
    out: torch.Tensor = scatter_ordered_impls(values, index, perm, offsets)
    return out


@_scatter_ordered_op.register_fake
def _(values, index, perm, offsets):
    """Fake-tensor shape inference rule for torch.compile."""
    return values.new_empty(_out_shape(values, offsets.shape[0] - 1))


@torch.library.custom_op("physicsnemo_ops::gather_rows", mutates_args=())
def _gather_rows_op(
    values: torch.Tensor, index: torch.Tensor, perm: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    """
    Gather rows of ``values`` by ``index`` (any device).

    Parameters
    ----------
    values : torch.Tensor
        Source rows ``(M, ...)``.
    index : torch.Tensor
        Row index ``(E,)``.
    perm : torch.Tensor
        Plan permutation (used by the backward).
    offsets : torch.Tensor
        Plan CSR pointer of length ``M + 1`` (used by the backward).

    Returns
    -------
    torch.Tensor
        Gathered rows ``(E, ...)``.
    """
    del perm, offsets
    # Advanced indexing, not index_select: under deterministic algorithms
    # index_select's forward takes a slower path (same values). It keeps a
    # permuted feature layout, so restride to the contiguous layout the fake
    # rule declares (a no-op for contiguous values).
    out = values[index]
    if out.stride() != _contiguous_strides(out.shape):
        out = torch.empty(out.shape, dtype=out.dtype, device=out.device).copy_(out)
    return out


@_gather_rows_op.register_fake
def _(values, index, perm, offsets):
    """Fake-tensor shape inference rule for torch.compile."""
    return values.new_empty(_out_shape(values, index.shape[0]))


def _contiguous_strides(shape: torch.Size) -> tuple[int, ...]:
    """
    Row-major strides of ``shape``, as ``torch.empty(shape)`` lays it out.

    Parameters
    ----------
    shape : torch.Size
        Tensor shape.

    Returns
    -------
    tuple of int
        Strides in elements.
    """
    strides, step = [], 1
    for size in reversed(shape):
        strides.append(step)
        step *= max(size, 1)
    return tuple(reversed(strides))


def _plan_setup_context(ctx, inputs, output) -> None:
    """
    Save the index and plan for either op's backward.

    Parameters
    ----------
    ctx : torch.autograd.function.FunctionCtx
        Autograd context to stash state on.
    inputs : tuple
        Forward inputs ``(values, index, perm, offsets)``.
    output : torch.Tensor
        Forward output (unused).
    """
    _, index, perm, offsets = inputs
    ctx.save_for_backward(index, perm, offsets)


def _gather_backward(ctx, grad_out):
    """
    Sum the gradients of rows gathered from the same source row.

    Parameters
    ----------
    ctx : torch.autograd.function.FunctionCtx
        Context populated by ``_plan_setup_context``.
    grad_out : torch.Tensor
        Gradient with respect to the gathered rows.

    Returns
    -------
    tuple
        Gradients for ``(values, index, perm, offsets)``; only ``values``
        receives one.
    """
    index, perm, offsets = ctx.saved_tensors
    return _scatter_ordered_op(grad_out, index, perm, offsets), None, None, None


def _ordered_backward(ctx, grad_out):
    """
    Give every summed row the gradient of its target row.

    Parameters
    ----------
    ctx : torch.autograd.function.FunctionCtx
        Context populated by ``_plan_setup_context``.
    grad_out : torch.Tensor
        Gradient with respect to the per-row sums.

    Returns
    -------
    tuple
        Gradients for ``(values, index, perm, offsets)``; only ``values``
        receives one.
    """
    index, perm, offsets = ctx.saved_tensors
    return _gather_rows_op(grad_out, index, perm, offsets), None, None, None


_gather_rows_op.register_autograd(_gather_backward, setup_context=_plan_setup_context)


_scatter_ordered_op.register_autograd(_ordered_backward, setup_context=_plan_setup_context)
