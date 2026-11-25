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
Abstract scatter / row-gather op definitions (unsorted index).

    scatter(values[E, ...], index[E], num_rows, init, plan, reduce) -> out[num_rows, ...]

    out[r, ...] = reduce over values[e, ...] with index[e] == r   (and init[r, ...])

    gather_rows(values[M, ...], index[E], plan) -> out[E, ...]

    out[e, ...] = values[index[e], ...]

    index_plan(index[E], num_rows) -> IndexPlan(perm[E], offsets[num_rows + 1])

Notes
-----
Semantics shared by all frontends (``torch_scatter.scatter`` parity on axis 0):

* ``reduce`` is ``"sum"``, ``"mean"``, ``"min"`` or ``"max"``.
* Rows without entries are 0. ``init`` (sum, min, max only) starts the
  reduction from an existing array instead: ``out = init + sum`` or
  ``min(init, rows)``; it has the output's shape and dtype.
* Every reduction is differentiable. ``min`` / ``max`` send the gradient to
  the lowest-index extremum of each row; behaviour with NaN is unspecified.
  ``gather_rows`` and ``scatter(reduce="sum")`` are each other's gradient.
* Index values lie in ``[0, num_rows)`` (``M`` for ``gather_rows``): no
  negative indexing. This is a precondition, trapped only under
  ``PHYSICSNEMO_OPS_SYNC_DEBUG=1``.
* **Determinism.** ``min`` / ``max`` are always reproducible. Floating-point
  ``sum`` / ``mean`` and the gradient of ``gather_rows`` use the fastest
  algorithm by default, which is not bitwise reproducible run to run; under
  ``physicsnemo_ops.use_deterministic_algorithms(True)`` they sum in a fixed
  order (a stable sort of the index).
* The plan is that stable sort: ``perm`` holds the positions of ``index`` in
  ascending index order (equal indices keep their original order) and
  ``offsets`` is the CSR pointer over ``index[perm]``. It depends only on the
  index, so it can be built once and reused; it is only used in
  deterministic mode. Both are integer arrays of the frontend's index type
  (int64, or int32 in JAX without x64).
* Dtypes: ``index`` int32/int64. ``values``: sum f16/bf16/f32/f64/i32/i64;
  mean f16/bf16/f32/f64; min/max f32/f64/i32/i64. ``gather_rows`` copies
  rows, so its ``values`` may have any dtype.
* All arrays are on the same device.
"""

from __future__ import annotations

from math import prod
from typing import Any, NamedTuple

from physicsnemo_ops._core.array import ArraySpec, same_device
from physicsnemo_ops._core.dtypes import DType, dtype_name, is_int
from physicsnemo_ops._core.registry import OpDef, register

INDEX_DTYPES = (DType.INT32, DType.INT64)

_FLOATS = (DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32, DType.FLOAT64)

#: Value dtypes of ``scatter`` by reduction.
SCATTER_DTYPES = {
    "sum": (*_FLOATS, DType.INT32, DType.INT64),
    "mean": _FLOATS,
    "min": (DType.FLOAT32, DType.FLOAT64, DType.INT32, DType.INT64),
    "max": (DType.FLOAT32, DType.FLOAT64, DType.INT32, DType.INT64),
}

#: Backend selectors of the comparison reductions.
MIN_OP_CODE = 0
MAX_OP_CODE = 1


class IndexPlan(NamedTuple):
    """
    A reusable sort of an index, built by ``index_plan``.

    Attributes
    ----------
    perm : array
        Positions of ``index`` in ascending index order (stable).
    offsets : array
        CSR pointer over ``index[perm]``, of length ``num_rows + 1``.
    """

    perm: Any
    offsets: Any


def fold_features(shape: tuple[int, ...]) -> tuple[int, int]:
    """
    Fold trailing feature dimensions into a single C axis.

    ``[N, d1, d2, ...] -> (N, d1*d2*...)``.

    Parameters
    ----------
    shape : tuple of int
        Array shape whose leading axis is the row axis.

    Returns
    -------
    n : int
        Number of rows (0 for an empty shape).
    c : int
        Product of the trailing feature dimensions (1 when there are none).
    """
    n = shape[0] if shape else 0
    return n, prod(shape[1:])


def _abstract_eval_rows(
    values_shape: tuple[int, ...], values_dtype: Any, num_rows: int
) -> tuple[tuple[int, ...], Any]:
    """
    Compute the output shape and dtype of ``scatter`` / ``gather_rows``.

    Parameters
    ----------
    values_shape : tuple of int
        Shape of ``values``; axis 0 is replaced.
    values_dtype : DType or Any
        Dtype of ``values`` (a framework dtype when it has no code).
    num_rows : int
        Size of the output's axis 0 (``E`` for ``gather_rows``).

    Returns
    -------
    shape : tuple of int
        ``(num_rows, *values_shape[1:])``.
    dtype : DType or Any
        Same as ``values_dtype``.
    """
    return (num_rows, *values_shape[1:]), values_dtype


def _validate_scatter(
    values: ArraySpec,
    index: ArraySpec,
    num_rows: int,
    init: ArraySpec | None = None,
    perm: ArraySpec | None = None,
    offsets: ArraySpec | None = None,
    reduce: str = "sum",
) -> None:
    """
    Validate ``scatter`` arguments.

    Parameters
    ----------
    values : ArraySpec
        Rows to reduce.
    index : ArraySpec
        Target row of each row of ``values``.
    num_rows : int
        Number of output rows.
    init : ArraySpec or None, optional
        Array the reduction starts from.
    perm : ArraySpec or None, optional
        ``perm`` of an ``IndexPlan`` for ``index``.
    offsets : ArraySpec or None, optional
        ``offsets`` of the same plan.
    reduce : str, optional
        ``"sum"``, ``"mean"``, ``"min"`` or ``"max"``.

    Raises
    ------
    TypeError
        If a dtype is unsupported for the reduction.
    ValueError
        If ``reduce`` is unknown, or shapes, ``num_rows``, ``init``, the plan
        or the devices are inconsistent.
    """
    if reduce not in SCATTER_DTYPES:
        raise ValueError(f"scatter: reduce must be one of {sorted(SCATTER_DTYPES)}, got {reduce!r}")
    if values.ndim < 1:
        raise ValueError("scatter: values must have at least 1 dimension")
    if index.ndim != 1 or index.shape[0] != values.shape[0]:
        raise ValueError(
            f"scatter: index must be 1-D and values and index must have the same length "
            f"({values.shape[0]}), got an index of shape {index.shape}"
        )
    if not is_int(num_rows) or num_rows < 0:
        raise ValueError("scatter: num_rows must be a non-negative int")
    if num_rows == 0 and values.shape[0] > 0:
        raise ValueError("scatter: num_rows == 0 with nonempty values")
    if values.dtype not in SCATTER_DTYPES[reduce]:
        raise TypeError(
            f"scatter: unsupported dtype {dtype_name(values.dtype)} for reduce={reduce!r}"
        )
    if index.dtype not in INDEX_DTYPES:
        raise TypeError(f"scatter: index must be int32/int64, got {dtype_name(index.dtype)}")
    arrays = [values, index]
    if init is not None:
        if reduce == "mean":
            raise ValueError("scatter: init is not supported with reduce='mean'")
        out_shape, out_dtype = _abstract_eval_rows(values.shape, values.dtype, num_rows)
        if init.shape != out_shape or init.dtype != out_dtype:
            raise ValueError(
                f"scatter: init must have shape {out_shape} and dtype {dtype_name(out_dtype)}, "
                f"got {init.shape} {dtype_name(init.dtype)}"
            )
        arrays.append(init)
    if (perm is None) != (offsets is None):
        raise ValueError("scatter: plan must have both perm and offsets")
    if perm is not None and offsets is not None:
        if perm.shape != index.shape:
            raise ValueError("scatter: plan was built for an index of a different length")
        if offsets.shape != (num_rows + 1,):
            raise ValueError("scatter: plan was built for a different num_rows")
        arrays += [perm, offsets]
    if not same_device(*arrays):
        raise ValueError("scatter: values, index, init and plan must be on the same device")
    if not all(a.is_c_contiguous() for a in arrays):
        raise ValueError("scatter: inputs must be C-contiguous")


def _validate_gather(
    values: ArraySpec,
    index: ArraySpec,
    perm: ArraySpec | None = None,
    offsets: ArraySpec | None = None,
) -> None:
    """
    Validate ``gather_rows`` arguments.

    Parameters
    ----------
    values : ArraySpec
        Rows to gather from.
    index : ArraySpec
        Row of ``values`` each output row copies.
    perm : ArraySpec or None, optional
        ``perm`` of an ``IndexPlan`` for ``index``.
    offsets : ArraySpec or None, optional
        ``offsets`` of the same plan.

    Raises
    ------
    TypeError
        If ``index`` is not int32/int64.
    ValueError
        If shapes, the plan or the devices are inconsistent.
    """
    if values.ndim < 1:
        raise ValueError("gather_rows: values must have at least 1 dimension")
    if index.dtype not in INDEX_DTYPES:
        raise TypeError(f"gather_rows: index must be int32/int64, got {dtype_name(index.dtype)}")
    if index.ndim != 1:
        raise ValueError("gather_rows: index must be 1-D")
    if (perm is None) != (offsets is None):
        raise ValueError("gather_rows: plan must have both perm and offsets")
    arrays = [values, index]
    if perm is not None and offsets is not None:
        if perm.shape != index.shape:
            raise ValueError("gather_rows: plan was built for an index of a different length")
        if offsets.shape != (values.shape[0] + 1,):
            raise ValueError("gather_rows: plan was built for a different number of rows")
        arrays += [perm, offsets]
    if not same_device(*arrays):
        raise ValueError("gather_rows: values, index and plan must be on the same device")


def _validate_plan(index: ArraySpec, num_rows: int) -> None:
    """
    Validate ``index_plan`` arguments.

    Parameters
    ----------
    index : ArraySpec
        Index to sort.
    num_rows : int
        Number of rows the index addresses.

    Raises
    ------
    TypeError
        If ``index`` is not int32/int64.
    ValueError
        If ``index`` is not 1-D or ``num_rows`` is negative.
    """
    if index.dtype not in INDEX_DTYPES:
        raise TypeError(f"index_plan: index must be int32/int64, got {dtype_name(index.dtype)}")
    if index.ndim != 1:
        raise ValueError("index_plan: index must be 1-D")
    if num_rows < 0:
        raise ValueError("index_plan: num_rows must be >= 0")


def _abstract_eval_plan(
    index_shape: tuple[int, ...], num_rows: int
) -> tuple[tuple[tuple[int, ...], DType], tuple[tuple[int, ...], DType]]:
    """
    Compute the shapes and dtypes of an ``IndexPlan``.

    Parameters
    ----------
    index_shape : tuple of int
        Shape of the index.
    num_rows : int
        Number of rows the index addresses.

    Returns
    -------
    perm : tuple
        ``(index_shape, INT64)``.
    offsets : tuple
        ``((num_rows + 1,), INT64)``.
    """
    return (tuple(index_shape), DType.INT64), ((num_rows + 1,), DType.INT64)


SCATTER = register(
    OpDef(
        name="scatter",
        data_dtypes=SCATTER_DTYPES["sum"],
        index_dtypes=INDEX_DTYPES,
        abstract_eval=_abstract_eval_rows,
        validate=_validate_scatter,
        workspace_bytes=None,
        notes=__doc__ or "",
    )
)

GATHER_ROWS = register(
    OpDef(
        name="gather_rows",
        data_dtypes=tuple(DType),  # rows are copied: any dtype, with or without a code
        index_dtypes=INDEX_DTYPES,
        abstract_eval=_abstract_eval_rows,
        validate=_validate_gather,
        workspace_bytes=None,
        notes=__doc__ or "",
    )
)

INDEX_PLAN = register(
    OpDef(
        name="index_plan",
        data_dtypes=(),
        index_dtypes=INDEX_DTYPES,
        abstract_eval=_abstract_eval_plan,
        validate=_validate_plan,
        workspace_bytes=None,
        notes=__doc__ or "",
    )
)
