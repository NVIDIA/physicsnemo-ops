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
JAX frontend for the unsorted-index ops: ``scatter``, ``gather_rows``, ``index_plan``.

The same semantics as the other frontends (``torch_scatter.scatter`` parity
on axis 0): rows without entries are 0 and every reduction is
differentiable. Floating-point sums use the fastest algorithm by default and
a fixed-order one under ``physicsnemo_ops.use_deterministic_algorithms(True)``;
the switch is read when a function is traced.

Read top-down: the public functions; the min / max helper; then the backend
paths (XLA FFI) with their custom gradients.
"""

from __future__ import annotations

from functools import partial

import jax.numpy as jnp
from jaxtyping import Int, Num

import jax
from physicsnemo_ops._core.determinism import are_deterministic_algorithms_enabled
from physicsnemo_ops.ops.scatter import GATHER_ROWS, INDEX_PLAN, SCATTER, IndexPlan

from ._dispatch import use_cuda_path
from ._spec import spec
from .segment_csr import _csr_sum, _extremum_by_ids


def scatter(
    values: Num[jax.Array, "n_elements ..."],
    index: Int[jax.Array, " n_elements"],
    num_rows: int,
    init: Num[jax.Array, "n_rows ..."] | None = None,
    plan: IndexPlan | None = None,
    *,
    reduce: str = "sum",
) -> Num[jax.Array, "n_rows ..."]:
    """
    Reduce the rows of ``values`` that share an index (``torch_scatter.scatter``).

    ``out[r] = reduce(values[e] for e with index[e] == r)``; rows without
    entries are 0. Differentiable for every reduction.

    Parameters
    ----------
    values : Num[jax.Array, "n_elements ..."]
        Rows to reduce. Trailing dimensions fold into a feature axis.
    index : Int[jax.Array, " n_elements"]
        Output row of each row of ``values``, in ``[0, num_rows)``, in any
        order.
    num_rows : int
        Number of output rows (a static Python int).
    init : Num[jax.Array, "n_rows ..."] or None, optional
        Start the reduction from this array: ``init + sum`` or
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
    Num[jax.Array, "n_rows ..."]
        The reduced rows, of shape ``(num_rows, *values.shape[1:])``.

    Notes
    -----
    Floating-point ``"sum"`` / ``"mean"`` are not bitwise reproducible run to
    run by default. Under ``physicsnemo_ops.use_deterministic_algorithms(True)``
    they sum in a fixed order, which is slower. ``"min"`` / ``"max"`` are
    always reproducible; their gradient goes to the lowest-index extremum of
    each row.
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
    if reduce in ("min", "max"):
        return _scatter_extremum(values, index, num_rows, init, reduce == "min")
    if are_deterministic_algorithms_enabled() and jnp.issubdtype(values.dtype, jnp.floating):
        if plan is None:
            plan = index_plan(index, num_rows)
        out = _csr_sum(values[plan.perm], plan.offsets)
    elif use_cuda_path(values, index, init):
        out = _scatter_sum(values, index, num_rows)
    else:
        # 16-bit floats accumulate in float32, so a long sum does not saturate.
        half = values.dtype in (jnp.float16, jnp.bfloat16)
        wide = values.astype(jnp.float32) if half else values
        out = jax.ops.segment_sum(wide, index, num_segments=num_rows).astype(values.dtype)
    if init is not None:
        out = out + init
    if reduce == "mean":
        ones = jnp.ones(index.shape, jnp.int32)
        counts = jax.ops.segment_sum(ones, index, num_segments=num_rows)
        counts = jnp.maximum(counts, 1).reshape(-1, *([1] * (values.ndim - 1)))
        out = out / counts.astype(out.dtype)
    return out


def gather_rows(
    values: Num[jax.Array, "n_rows ..."],
    index: Int[jax.Array, " n_elements"],
    plan: IndexPlan | None = None,
) -> Num[jax.Array, "n_elements ..."]:
    """
    Gather rows: ``out[e] = values[index[e]]``.

    The same as ``values[index]``. Its gradient sums rows that share an
    index, like ``scatter(reduce="sum")``: fast by default, in a fixed order
    in deterministic mode.

    Parameters
    ----------
    values : Num[jax.Array, "n_rows ..."]
        Rows to gather from.
    index : Int[jax.Array, " n_elements"]
        Row of ``values`` each output row copies, in ``[0, n_rows)``.
    plan : IndexPlan or None, optional
        ``index_plan(index, values.shape[0])``, to reuse the sort that the
        deterministic gradient needs. Ignored otherwise.

    Returns
    -------
    Num[jax.Array, "n_elements ..."]
        The gathered rows, of shape ``(E, *values.shape[1:])``.
    """
    plan_specs = () if plan is None else (spec(plan.perm), spec(plan.offsets))
    GATHER_ROWS.validate(spec(values), spec(index), *plan_specs)
    if not are_deterministic_algorithms_enabled():
        return values[index]
    if plan is None:
        plan = index_plan(index, values.shape[0])
    out: jax.Array = _gather(values, index, plan.perm, plan.offsets)
    return out


def index_plan(index: Int[jax.Array, " n_elements"], num_rows: int) -> IndexPlan:
    """
    Build the sorted-index plan used by ``gather_rows`` / ``scatter``.

    Parameters
    ----------
    index : Int[jax.Array, " n_elements"]
        1-D int32/int64 row index with values in ``[0, num_rows)``
        (precondition, not checked).
    num_rows : int
        Number of target rows (static under ``jit``).

    Returns
    -------
    IndexPlan
        ``(perm, offsets)``, integer arrays (int32 unless x64 is enabled).

    Raises
    ------
    TypeError
        If ``index`` is not int32/int64.
    ValueError
        If ``index`` is not 1-D or ``num_rows`` is negative.
    """
    INDEX_PLAN.validate(spec(index), num_rows)
    perm = jnp.argsort(index, stable=True)
    offsets = jnp.searchsorted(index[perm], jnp.arange(num_rows + 1, dtype=index.dtype))
    offsets = offsets.astype(perm.dtype)
    return IndexPlan(perm, offsets)


def _scatter_extremum(
    values: jax.Array, index: jax.Array, num_rows: int, init: jax.Array | None, low: bool
) -> jax.Array:
    """
    Reduce rows by min / max, with the gradient on the lowest-index extremum.

    Parameters
    ----------
    values : jax.Array
        Rows to reduce.
    index : jax.Array
        Output row of each row of ``values``.
    num_rows : int
        Number of output rows.
    init : jax.Array or None
        Array the reduction starts from.
    low : bool
        True for min, False for max.

    Returns
    -------
    jax.Array
        The extrema; rows without entries are 0, or ``init``.
    """
    detached = jax.lax.stop_gradient(values)
    if use_cuda_path(values, index):
        target = "pno_segment_min" if low else "pno_segment_max"
        best = _extremum_ffi(target, detached, index, num_rows)
    else:
        reduce = jax.ops.segment_min if low else jax.ops.segment_max
        best = reduce(detached, index, num_segments=num_rows)
    out, arg = _extremum_by_ids(values, index, num_rows, best)
    if init is None:
        return out
    combine = jnp.minimum if low else jnp.maximum
    return combine(init, jnp.where(arg >= 0, out, init))


@partial(jax.custom_vjp, nondiff_argnums=(2,))
def _scatter_sum(values: jax.Array, index: jax.Array, num_rows: int) -> jax.Array:
    """
    Compute the segment sum through the FFI handler, under a custom VJP.

    Parameters
    ----------
    values : jax.Array
        Rows to reduce, shape ``(n_rows, ...)``.
    index : jax.Array
        Destination segment index for each row of ``values``.
    num_rows : int
        Number of output segments (static Python int; nondiff argnum).

    Returns
    -------
    jax.Array
        Per-segment sums of shape ``(num_rows, *values.shape[1:])``.

    Notes
    -----
    ``index`` is an ARRAY argument and therefore NOT in
    nondiff_argnums — it flows through the vjp residuals and gets a None
    cotangent, per the jax.custom_vjp documentation.
    """
    d = spec(values)
    out_shape, _ = SCATTER.abstract_eval(d.shape, d.dtype, num_rows)
    out_type = jax.ShapeDtypeStruct(out_shape, values.dtype)
    call = jax.ffi.ffi_call("pno_segment_sum_fwd", out_type, vmap_method="sequential")
    return call(values, index)


def _sum_fwd(values: jax.Array, index: jax.Array, num_rows: int):
    """
    Run the custom-VJP forward rule: primal output plus residuals.

    Parameters
    ----------
    values : jax.Array
        Rows to reduce, shape ``(n_rows, ...)``.
    index : jax.Array
        Destination segment index for each row of ``values``.
    num_rows : int
        Number of output segments (static Python int; nondiff argnum).

    Returns
    -------
    tuple[jax.Array, jax.Array]
        The primal output and ``index`` saved as the residual for the
        backward gather.

    Notes
    -----
    Calls the custom_vjp-wrapped op (not the raw FFI) so that when an OUTER
    differentiation traces through this forward rule (reverse-over-reverse,
    e.g. hessians), it re-enters the custom_vjp rule instead of hitting the
    non-differentiable FFI call.
    """
    return _scatter_sum(values, index, num_rows), index


def _sum_bwd(num_rows: int, index: jax.Array, grad_out: jax.Array):
    """
    Run the custom-VJP backward rule: gather cotangents back to rows.

    Parameters
    ----------
    num_rows : int
        Number of output segments (static Python int; nondiff argnum).
    index : jax.Array
        Residual saved by ``_sum_fwd``; destination segment index per row.
    grad_out : jax.Array
        Cotangent of the output, shape ``(num_rows, ...)``.

    Returns
    -------
    tuple[jax.Array, None]
        Cotangents for ``(values, index)``. The values cotangent is a
        gather — native and differentiable, so rev-over-rev hessians work;
        ``index`` gets a None cotangent.
    """
    return jnp.take(grad_out, index, axis=0), None


_scatter_sum.defvjp(_sum_fwd, _sum_bwd)


def _extremum_ffi(target: str, values: jax.Array, index: jax.Array, num_rows: int) -> jax.Array:
    """
    Invoke a compiled segment-reduce XLA FFI handler by target name.

    Parameters
    ----------
    target : str
        FFI target name (``"pno_segment_min"`` or ``"pno_segment_max"``).
    values : jax.Array
        Rows to reduce, shape ``(n_rows, ...)``.
    index : jax.Array
        Destination segment index for each row of ``values``.
    num_rows : int
        Number of output segments (static Python int).

    Returns
    -------
    jax.Array
        Per-segment reductions of shape ``(num_rows, *values.shape[1:])``.

    Notes
    -----
    ``vmap_method="sequential"`` is generically correct for a leading-axis
    reduction.
    """
    d = spec(values)
    out_shape, _ = SCATTER.abstract_eval(d.shape, d.dtype, num_rows)
    out_type = jax.ShapeDtypeStruct(out_shape, values.dtype)
    return jax.ffi.ffi_call(target, out_type, vmap_method="sequential")(values, index)


@jax.custom_vjp
def _gather(values: jax.Array, index: jax.Array, perm: jax.Array, offsets: jax.Array) -> jax.Array:
    """
    Gather rows, with the plan's scatter-sum as the gradient.

    Parameters
    ----------
    values : jax.Array
        Source rows ``(M, ...)``.
    index : jax.Array
        Row index ``(E,)``.
    perm : jax.Array
        Plan permutation (used by the gradient).
    offsets : jax.Array
        Plan CSR pointer (used by the gradient).

    Returns
    -------
    jax.Array
        ``values[index]``.
    """
    return values[index]


def _gather_fwd(values, index, perm, offsets):
    """
    Run the gather and keep the plan for the gradient.

    Parameters
    ----------
    values : jax.Array
        Source rows.
    index : jax.Array
        Row index.
    perm : jax.Array
        Plan permutation.
    offsets : jax.Array
        Plan CSR pointer.

    Returns
    -------
    tuple
        The gathered rows and the ``(perm, offsets)`` residuals.
    """
    return values[index], (perm, offsets)


def _gather_bwd(residuals, grad_out):
    """
    Sum the gradient of every gathered row into its source row.

    Parameters
    ----------
    residuals : tuple
        ``(perm, offsets)`` kept by the forward rule.
    grad_out : jax.Array
        Cotangent of the gathered rows.

    Returns
    -------
    tuple
        The cotangent of ``values``; the integer arguments get None.
    """
    perm, offsets = residuals
    return _csr_sum(grad_out[perm], offsets), None, None, None


_gather.defvjp(_gather_fwd, _gather_bwd)
