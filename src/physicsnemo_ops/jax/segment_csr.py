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
JAX frontend for the CSR segment ops: ``segment_csr`` and ``gather_csr``.

The same semantics as the other frontends (empty segments are 0 for every
reduction; every reduction is differentiable). On CUDA the reductions run in
the compiled backend through XLA FFI, with custom VJPs; elsewhere they are
``jax.ops`` code that JAX differentiates itself.

Read top-down: the public functions; the native implementations; then the
backend paths with their custom gradients.
"""

from __future__ import annotations

from functools import partial

import jax.numpy as jnp
import numpy as np
from jaxtyping import Int, Num

import jax
from physicsnemo_ops.ops.scatter import MIN_OP_CODE
from physicsnemo_ops.ops.segment_csr import (
    CSR_OP_CODES,
    GATHER_CSR,
    MEAN_OP_CODE,
    SEGMENT_CSR,
    SUM_OP_CODE,
)

from ._dispatch import use_cuda_path
from ._spec import dtype_code, spec


def segment_csr(
    values: Num[jax.Array, "n_elements ..."],
    offsets: Int[jax.Array, " n_segments_plus_1"],
    *,
    reduce: str = "sum",
    ddof: int = 0,
    return_indices: bool = False,
) -> (
    Num[jax.Array, "n_segments ..."]
    | tuple[Num[jax.Array, "n_segments ..."], Int[jax.Array, "n_segments ..."]]
):
    """
    Reduce contiguous row ranges of ``values`` (``torch_scatter.segment_csr``).

    ``out[s] = reduce(values[offsets[s]:offsets[s + 1]])``; empty segments
    are 0. Differentiable for every reduction.

    Parameters
    ----------
    values : Num[jax.Array, "n_elements ..."]
        Rows to reduce, sorted by segment. Trailing dimensions fold into a
        feature axis.
    offsets : Int[jax.Array, " n_segments_plus_1"]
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
    Num[jax.Array, "n_segments ..."] or tuple
        The reduced rows, of shape ``(S, *values.shape[1:])``; with
        ``return_indices``, ``(out, indices)``.

    Notes
    -----
    The gradient of ``"min"`` / ``"max"`` goes to the returned index alone.
    """
    SEGMENT_CSR.validate(spec(values), spec(offsets), reduce, ddof, return_indices)
    op_code = CSR_OP_CODES[reduce]
    cuda = use_cuda_path(values, offsets)
    if reduce == "sum":
        return _csr_sum(values, offsets)
    if reduce not in ("min", "max"):
        if cuda:
            return _csr_arith(values, offsets, op_code, ddof)
        return _native(values, offsets, op_code, ddof)
    if not cuda:
        out, arg = _native_extremum(values, offsets, op_code)
        return (out, arg) if return_indices else out
    out = _csr_extremum(values, offsets, op_code)
    if not return_indices:
        return out
    # shortcut: a second kernel call for the indices; return them from
    # _csr_extremum's custom VJP if this shows up in a profile.
    return out, _csr_arg_ffi(jax.lax.stop_gradient(values), offsets, op_code)[1]


def gather_csr(
    values: Num[jax.Array, "n_segments ..."],
    offsets: Int[jax.Array, " n_segments_plus_1"],
    num_rows: int | None = None,
) -> Num[jax.Array, "n_elements ..."]:
    """
    Give every row of each CSR segment that segment's row of ``values``.

    ``out[offsets[s]:offsets[s+1], ...] = values[s, ...]`` — the transpose
    of ``segment_csr(reduce="sum")``. Use it to hand per-segment values back to the
    rows of the segments (per-graph features to nodes).

    Parameters
    ----------
    values : Num[jax.Array, "n_segments ..."]
        One row per segment; trailing dimensions are features.
    offsets : Int[jax.Array, " n_segments_plus_1"]
        Monotone int32/int64 CSR pointer with ``offsets[0] == 0``.
    num_rows : int, optional
        ``offsets[-1]``, the number of output rows. Required under ``jit``
        (the output shape must be static); otherwise it is read from
        ``offsets``.

    Returns
    -------
    Num[jax.Array, "n_elements ..."]
        Rows of shape ``(num_rows, *values.shape[1:])``.

    Raises
    ------
    TypeError
        If ``offsets`` is not int32/int64.
    ValueError
        If shapes are inconsistent, or ``num_rows`` is missing inside
        ``jit``, ``grad`` or ``vmap``.

    Notes
    -----
    Plain ``jax.numpy`` math, differentiated by JAX.
    """
    GATHER_CSR.validate(spec(values), spec(offsets), num_rows)
    # A concrete offsets array is read on the host (also when it is a constant
    # of a traced function); a traced one cannot be.
    last = None if isinstance(offsets, jax.core.Tracer) else int(np.asarray(offsets)[-1])
    if num_rows is None:
        if last is None:
            raise ValueError(
                "gather_csr: num_rows is needed inside jit, grad or vmap "
                "(the output shape must be static)"
            )
        num_rows = last
    elif last is not None and last != num_rows:
        raise ValueError(
            f"gather_csr: num_rows ({num_rows}) is out of range: offsets[-1] is {last}"
        )
    return _repeat_segments(values, offsets, num_rows)


def _csr_sum(values: jax.Array, offsets: jax.Array) -> jax.Array:
    """
    Sum contiguous row ranges in a fixed order (also ``scatter``'s deterministic sum).

    Parameters
    ----------
    values : jax.Array
        Rows to sum, sorted by segment.
    offsets : jax.Array
        CSR segment pointer.

    Returns
    -------
    jax.Array
        Per-segment sums.
    """
    if use_cuda_path(values, offsets):
        out: jax.Array = _csr_arith(values, offsets, SUM_OP_CODE, 0)
        return out
    return _native(values, offsets, SUM_OP_CODE, 0)


def _native(values: jax.Array, offsets: jax.Array, op_code: int, ddof: int) -> jax.Array:
    """
    Compute a sum / mean / var CSR reduction with native jax.ops (non-CUDA backends).

    Empty segments are 0 in every mode.

    Parameters
    ----------
    values : jax.Array
        Rows to reduce.
    offsets : jax.Array
        CSR segment pointer.
    op_code : int
        Reduction selector.
    ddof : int
        Delta degrees of freedom (var only).

    Returns
    -------
    jax.Array
        Per-segment reductions.
    """
    num_segments = offsets.shape[0] - 1
    ids = _native_ids(offsets, values.shape[0])
    n = _counts_view(offsets, values.ndim)
    if op_code == SUM_OP_CODE:
        total = jax.ops.segment_sum(_wide(values), ids, num_segments=num_segments)
        return total.astype(values.dtype)
    if op_code == MEAN_OP_CODE:
        total = jax.ops.segment_sum(_wide(values), ids, num_segments=num_segments)
        return (total / jnp.maximum(n, 1).astype(total.dtype)).astype(values.dtype)
    # Two passes (mean, then squared deviations): one pass of
    # sum(x^2) - sum(x) * mean cancels in float32 when the mean is large.
    acc = _wide(values)
    mean = jax.ops.segment_sum(acc, ids, num_segments=num_segments) / jnp.maximum(n, 1)
    deviation = acc - mean[ids]
    total = jax.ops.segment_sum(deviation * deviation, ids, num_segments=num_segments)
    denom = n - ddof
    return jnp.where(denom > 0, total / jnp.maximum(denom, 1), 0.0).astype(values.dtype)


def _native_extremum(
    values: jax.Array, offsets: jax.Array, op_code: int
) -> tuple[jax.Array, jax.Array]:
    """
    Compute a min / max CSR reduction and its indices with native jax.ops.

    Parameters
    ----------
    values : jax.Array
        Rows to reduce.
    offsets : jax.Array
        CSR segment pointer.
    op_code : int
        ``MIN_OP_CODE`` or ``MAX_OP_CODE``.

    Returns
    -------
    tuple of jax.Array
        ``(out, arg)``: the extrema (0 for empty segments) and the int32
        row index of each (-1 for empty segments).
    """
    num_segments = offsets.shape[0] - 1
    ids = _native_ids(offsets, values.shape[0])
    reduce = jax.ops.segment_min if op_code == MIN_OP_CODE else jax.ops.segment_max
    best = reduce(jax.lax.stop_gradient(values), ids, num_segments=num_segments)
    return _extremum_by_ids(values, ids, num_segments, best)


def _extremum_by_ids(
    values: jax.Array, ids: jax.Array, num_rows: int, best: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """
    Gather the lowest-index extremum of each output row.

    The output is gathered from ``values``, so its gradient goes to that row
    alone.

    Parameters
    ----------
    values : jax.Array
        Rows that were reduced.
    ids : jax.Array
        Output row of each row of ``values``.
    num_rows : int
        Number of output rows.
    best : jax.Array
        The extrema (any value in rows without entries); not differentiated.

    Returns
    -------
    tuple of jax.Array
        ``(out, arg)``: the extrema (0 for rows without entries) and the
        int32 row index of each (-1 for rows without entries).
    """
    num_elements = values.shape[0]
    shape = (num_rows, *values.shape[1:])
    if num_elements == 0:
        return jnp.zeros(shape, values.dtype), jnp.full(shape, -1, jnp.int32)
    row = jnp.arange(num_elements, dtype=jnp.int32).reshape(-1, *([1] * (values.ndim - 1)))
    candidate = jnp.where(jax.lax.stop_gradient(values) == best[ids], row, num_elements)
    # Rows without entries keep segment_min's identity, which is >= num_elements.
    arg = jax.ops.segment_min(candidate, ids, num_segments=num_rows)
    filled = arg < num_elements
    gathered = jnp.take_along_axis(values, jnp.where(filled, arg, 0), axis=0)
    out = jnp.where(filled, gathered, 0).astype(values.dtype)
    return out, jnp.where(filled, arg, -1).astype(jnp.int32)


def _native_ids(offsets: jax.Array, num_elements: int) -> jax.Array:
    """
    Expand a CSR pointer to per-element segment ids for native fallbacks.

    Parameters
    ----------
    offsets : jax.Array
        CSR segment pointer, 1-D of length ``S + 1``.
    num_elements : int
        Static total element count.

    Returns
    -------
    jax.Array
        Segment id per element row.
    """
    # The segment of element e is the last one whose start is <= e. Elements
    # before offsets[0] or from offsets[-1] on belong to no segment: they get
    # the id S, which the segment reductions drop.
    num_segments = offsets.shape[0] - 1
    ids = jnp.searchsorted(offsets, jnp.arange(num_elements, dtype=offsets.dtype), side="right") - 1
    return jnp.where(ids < 0, num_segments, ids)


def _wide(values: jax.Array) -> jax.Array:
    """
    Widen 16-bit floats to float32, so a sum does not saturate.

    Parameters
    ----------
    values : jax.Array
        Values to accumulate.

    Returns
    -------
    jax.Array
        ``values`` in float32 when it is float16 / bfloat16, else unchanged.
    """
    return values.astype(jnp.float32) if values.dtype in (jnp.float16, jnp.bfloat16) else values


def _counts_view(offsets: jax.Array, ndim: int) -> jax.Array:
    """
    Return per-segment lengths shaped to broadcast over feature axes.

    Parameters
    ----------
    offsets : jax.Array
        CSR segment pointer, 1-D of length ``S + 1``.
    ndim : int
        Rank of the tensor the counts must broadcast against.

    Returns
    -------
    jax.Array
        Segment lengths of shape ``(S, 1, ..., 1)``.
    """
    counts = jnp.diff(offsets)
    return counts.reshape((counts.shape[0],) + (1,) * (ndim - 1))


def _repeat_segments(per_segment: jax.Array, offsets: jax.Array, num_elements: int) -> jax.Array:
    """
    Broadcast per-segment rows back to element rows.

    Parameters
    ----------
    per_segment : jax.Array
        Per-segment tensor of shape ``(S, ...)``.
    offsets : jax.Array
        CSR segment pointer, 1-D of length ``S + 1``.
    num_elements : int
        Static total element count (``offsets[-1]``).

    Returns
    -------
    jax.Array
        Element-aligned tensor of shape ``(num_elements, ...)``.
    """
    counts = jnp.diff(offsets)
    return jnp.repeat(per_segment, counts, axis=0, total_repeat_length=num_elements)


@partial(jax.custom_vjp, nondiff_argnums=(2, 3))
def _csr_arith(values: jax.Array, offsets: jax.Array, op_code: int, ddof: int) -> jax.Array:
    """
    Compute a sum/mean/var CSR reduction through the FFI, under a custom VJP.

    Parameters
    ----------
    values : jax.Array
        Rows to reduce, shape ``(n_elements, ...)``.
    offsets : jax.Array
        CSR segment pointer (array argument: None cotangent).
    op_code : int
        Reduction selector (nondiff argnum).
    ddof : int
        Delta degrees of freedom (nondiff argnum).

    Returns
    -------
    jax.Array
        Per-segment reductions.
    """
    return _csr_ffi(values, offsets, op_code, ddof)


def _csr_arith_fwd(values: jax.Array, offsets: jax.Array, op_code: int, ddof: int):
    """
    Run the custom-VJP forward rule for the arithmetic reductions.

    Parameters
    ----------
    values : jax.Array
        Rows to reduce.
    offsets : jax.Array
        CSR segment pointer.
    op_code : int
        Reduction selector (nondiff argnum).
    ddof : int
        Delta degrees of freedom (nondiff argnum).

    Returns
    -------
    tuple
        The primal output and ``(values, offsets)`` residuals.

    Notes
    -----
    Calls the custom_vjp-wrapped op so reverse-over-reverse re-enters the
    VJP rule instead of the raw FFI call.
    """
    return _csr_arith(values, offsets, op_code, ddof), (values, offsets)


def _csr_arith_bwd(op_code: int, ddof: int, residuals, grad_out: jax.Array):
    """
    Run the custom-VJP backward rule for the arithmetic reductions.

    Parameters
    ----------
    op_code : int
        Reduction selector (nondiff argnum).
    ddof : int
        Delta degrees of freedom (nondiff argnum).
    residuals : tuple
        ``(values, offsets)`` saved by the forward rule.
    grad_out : jax.Array
        Cotangent of the output.

    Returns
    -------
    tuple
        Cotangents for ``(values, offsets)``; offsets gets None.
    """
    values, offsets = residuals
    num_elements = values.shape[0]
    if op_code == SUM_OP_CODE:
        grad = _repeat_segments(grad_out, offsets, num_elements)
    elif op_code == MEAN_OP_CODE:
        n = _counts_view(offsets, grad_out.ndim)
        scaled = grad_out / jnp.maximum(n, 1).astype(grad_out.dtype)
        grad = _repeat_segments(scaled, offsets, num_elements)
    else:  # VAR_OP_CODE
        mean = _csr_arith(values, offsets, MEAN_OP_CODE, 0)
        n = _counts_view(offsets, grad_out.ndim)
        denom = (n - ddof).astype(grad_out.dtype)
        scaled = jnp.where(denom > 0, grad_out * 2.0 / jnp.maximum(denom, 1), 0.0)
        grad = _repeat_segments(scaled, offsets, num_elements) * (
            values - _repeat_segments(mean, offsets, num_elements)
        )
    return grad, None


_csr_arith.defvjp(_csr_arith_fwd, _csr_arith_bwd)


@partial(jax.custom_vjp, nondiff_argnums=(2,))
def _csr_extremum(values: jax.Array, offsets: jax.Array, op_code: int) -> jax.Array:
    """
    Compute a min/max CSR reduction through the FFI, under a custom VJP.

    Parameters
    ----------
    values : jax.Array
        Rows to reduce.
    offsets : jax.Array
        CSR segment pointer (array argument: None cotangent).
    op_code : int
        ``MIN_OP_CODE`` or ``MAX_OP_CODE`` (nondiff argnum).

    Returns
    -------
    jax.Array
        Per-segment extrema (empty segments are 0).
    """
    return _csr_ffi(values, offsets, op_code, 0)


def _csr_extremum_fwd(values: jax.Array, offsets: jax.Array, op_code: int):
    """
    Run the custom-VJP forward rule for min/max: keep the extremum indices.

    Parameters
    ----------
    values : jax.Array
        Rows to reduce.
    offsets : jax.Array
        CSR segment pointer.
    op_code : int
        ``MIN_OP_CODE`` or ``MAX_OP_CODE`` (nondiff argnum).

    Returns
    -------
    tuple
        The primal output and ``(arg, num_elements)`` residuals for the
        backward scatter.
    """
    out, arg = _csr_arg_ffi(values, offsets, op_code)
    return out, (arg, values.shape[0])


def _csr_extremum_bwd(op_code: int, residuals, grad_out: jax.Array):
    """
    Scatter ``grad_out`` back to the extremum positions.

    Parameters
    ----------
    op_code : int
        Reduction selector (nondiff argnum).
    residuals : tuple
        ``(arg, num_elements)`` saved by the forward rule.
    grad_out : jax.Array
        Cotangent of the output.

    Returns
    -------
    tuple
        Cotangents for ``(values, offsets)``; offsets gets None.

    Notes
    -----
    Each output element has exactly one source row and sources never collide
    across segments — a deterministic, collision-free scatter. Empty
    segments (arg == -1) are masked out.
    """
    arg, num_elements = residuals
    mask = arg >= 0
    safe = jnp.maximum(arg, 0)
    grad = jnp.zeros((num_elements, *grad_out.shape[1:]), dtype=grad_out.dtype)
    contrib = jnp.where(mask, grad_out, 0)
    # Feature axes index themselves; axis 0 comes from `arg`.
    grad = grad.at[safe, *jnp.ix_(*map(jnp.arange, grad_out.shape[1:]))].add(contrib)
    return grad, None


_csr_extremum.defvjp(_csr_extremum_fwd, _csr_extremum_bwd)


def _csr_ffi(values: jax.Array, offsets: jax.Array, op_code: int, ddof: int) -> jax.Array:
    """
    Invoke the compiled ``pno_segment_reduce_csr`` XLA FFI handler.

    Parameters
    ----------
    values : jax.Array
        Rows to reduce, shape ``(n_elements, ...)``.
    offsets : jax.Array
        CSR segment pointer, 1-D of length ``S + 1``.
    op_code : int
        Reduction selector (static Python int).
    ddof : int
        Delta degrees of freedom (var only; static Python int).

    Returns
    -------
    jax.Array
        Per-segment reductions of shape ``(S, *values.shape[1:])``.
    """
    shape, _ = SEGMENT_CSR.abstract_eval(
        values.shape, dtype_code(values.dtype), offsets.shape[0] - 1
    )
    out_type = jax.ShapeDtypeStruct(shape, values.dtype)
    return jax.ffi.ffi_call("pno_segment_reduce_csr", out_type, vmap_method="sequential")(
        values, offsets, op=np.int32(op_code), ddof=np.int32(ddof)
    )


def _csr_arg_ffi(
    values: jax.Array, offsets: jax.Array, op_code: int
) -> tuple[jax.Array, jax.Array]:
    """
    Invoke ``pno_segment_reduce_csr_arg`` (min/max with extremum indices).

    Parameters
    ----------
    values : jax.Array
        Rows to reduce, shape ``(n_elements, ...)``.
    offsets : jax.Array
        CSR segment pointer, 1-D of length ``S + 1``.
    op_code : int
        ``MIN_OP_CODE`` or ``MAX_OP_CODE`` (static Python int).

    Returns
    -------
    out : jax.Array
        Per-segment extrema.
    arg : jax.Array
        Int32 extremum element indices (-1 for empty segments).
    """
    (shape, _), (arg_shape, _) = SEGMENT_CSR.abstract_eval(
        values.shape, dtype_code(values.dtype), offsets.shape[0] - 1, True
    )
    out_types = (
        jax.ShapeDtypeStruct(shape, values.dtype),
        jax.ShapeDtypeStruct(arg_shape, jnp.int32),
    )
    out, arg = jax.ffi.ffi_call("pno_segment_reduce_csr_arg", out_types, vmap_method="sequential")(
        values, offsets, op=np.int32(op_code)
    )
    return out, arg
