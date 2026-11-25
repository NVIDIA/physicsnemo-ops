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
Abstract CSR segment op definitions (rows sorted by segment).

    segment_csr(values[E, ...], offsets[S+1], reduce) -> out[S, ...]

    out[s, ...] = reduce over values[offsets[s]:offsets[s+1], ...]

    gather_csr(values[S, ...], offsets[S+1], num_rows) -> out[num_rows, ...]

    out[offsets[s]:offsets[s+1], ...] = values[s, ...]

Notes
-----
Semantics shared by all frontends (``torch_scatter.segment_csr`` /
``gather_csr`` parity on axis 0):

* ``reduce`` is ``"sum"``, ``"mean"``, ``"var"``, ``"min"`` or ``"max"``.
* ``offsets`` is a monotone CSR pointer: ``0 == offsets[0] <= ... <=
  offsets[S] == E``. Monotonicity is a precondition, trapped only under
  ``PHYSICSNEMO_OPS_SYNC_DEBUG=1``. ``values`` and ``offsets`` are on the
  same device.
* **Empty segments are 0** for every reduction, as in ``scatter``.
* **Deterministic**: bitwise run-to-run reproducible at fixed shapes.
* Every reduction is differentiable.
* ``var`` is the population variance by default (``ddof=0``); ``ddof=1``
  gives Bessel's correction, and segments with ``n - ddof <= 0`` return 0.
* ``min`` / ``max`` can also return the extremum index (int32; lowest index
  on ties, -1 for empty segments); their gradient flows to that element.
* Dtypes: sum f16/bf16/f32/f64/i32/i64; mean/var f16/bf16/f32/f64 (cast int
  data explicitly); min/max f32/f64/i32/i64.
* ``gather_csr`` is the transpose of ``segment_csr(reduce="sum")`` (each is
  the other's gradient). It copies rows, so ``values`` may have any dtype.
  ``num_rows`` is ``offsets[S]``; a frontend reads it from ``offsets`` when
  it is not given.
"""

from __future__ import annotations

from typing import Any

from physicsnemo_ops._core.array import ArraySpec, same_device
from physicsnemo_ops._core.dtypes import DType, dtype_name
from physicsnemo_ops._core.registry import OpDef, register
from physicsnemo_ops.ops.scatter import INDEX_DTYPES, MAX_OP_CODE, MIN_OP_CODE, SCATTER_DTYPES

SUM_OP_CODE = 2
MEAN_OP_CODE = 3
VAR_OP_CODE = 4

#: Backend selector of each reduction.
CSR_OP_CODES = {
    "sum": SUM_OP_CODE,
    "mean": MEAN_OP_CODE,
    "var": VAR_OP_CODE,
    "min": MIN_OP_CODE,
    "max": MAX_OP_CODE,
}

#: Value dtypes of ``segment_csr`` by reduction (the same as ``scatter``'s).
CSR_DTYPES = {**SCATTER_DTYPES, "var": SCATTER_DTYPES["mean"]}


def _abstract_eval(
    values_shape: tuple[int, ...],
    values_dtype: Any,
    num_segments: int,
    return_indices: bool = False,
) -> Any:
    """
    Compute the output shape(s) and dtype(s) of ``segment_csr`` / ``gather_csr``.

    Parameters
    ----------
    values_shape : tuple of int
        Shape of ``values``; axis 0 is replaced.
    values_dtype : DType or Any
        Dtype of ``values``.
    num_segments : int
        Size of the output's axis 0 (``num_rows`` for ``gather_csr``).
    return_indices : bool, optional
        Also describe the extremum indices (``segment_csr`` min / max).

    Returns
    -------
    tuple
        ``(shape, dtype)`` of the output; with ``return_indices``,
        ``((shape, dtype), (shape, INT32))``.
    """
    out = ((num_segments, *values_shape[1:]), values_dtype)
    return (out, (out[0], DType.INT32)) if return_indices else out


def _validate(
    values: ArraySpec,
    offsets: ArraySpec,
    reduce: str = "sum",
    ddof: int = 0,
    return_indices: bool = False,
) -> None:
    """
    Validate ``segment_csr`` arguments.

    Parameters
    ----------
    values : ArraySpec
        Rows to reduce, sorted by segment.
    offsets : ArraySpec
        CSR segment pointer of length ``S + 1``.
    reduce : str, optional
        ``"sum"``, ``"mean"``, ``"var"``, ``"min"`` or ``"max"``.
    ddof : int, optional
        Delta degrees of freedom (``"var"`` only): 0 or 1.
    return_indices : bool, optional
        Whether the extremum indices are requested (``"min"`` / ``"max"`` only).

    Raises
    ------
    TypeError
        If a dtype is unsupported for the reduction.
    ValueError
        If ``reduce`` is unknown, an option does not apply to it, or shapes
        or devices are inconsistent.
    """
    if reduce not in CSR_DTYPES:
        raise ValueError(f"segment_csr: reduce must be one of {sorted(CSR_DTYPES)}, got {reduce!r}")
    if ddof not in (0, 1) or (ddof and reduce != "var"):
        raise ValueError("segment_csr: ddof must be 0 or 1, and applies to reduce='var' only")
    if return_indices and reduce not in ("min", "max"):
        raise ValueError("segment_csr: return_indices applies to reduce='min' / 'max' only")
    if values.ndim < 1:
        raise ValueError("segment_csr: values must have at least 1 dimension")
    if offsets.ndim != 1 or offsets.shape[0] < 1:
        raise ValueError("segment_csr: offsets must be 1-D with length S + 1 >= 1")
    if values.dtype not in CSR_DTYPES[reduce]:
        hint = " (cast to a float dtype)" if reduce in ("mean", "var") else ""
        raise TypeError(
            f"segment_csr: unsupported dtype {dtype_name(values.dtype)} for reduce={reduce!r}{hint}"
        )
    if offsets.dtype not in INDEX_DTYPES:
        raise TypeError(
            f"segment_csr: offsets must be int32/int64, got {dtype_name(offsets.dtype)}"
        )
    if not same_device(values, offsets):
        raise ValueError("segment_csr: values and offsets must be on the same device")
    if not values.is_c_contiguous() or not offsets.is_c_contiguous():
        raise ValueError("segment_csr: inputs must be C-contiguous")


def _validate_gather(values: ArraySpec, offsets: ArraySpec, num_rows: int | None = None) -> None:
    """
    Validate ``gather_csr`` arguments.

    Parameters
    ----------
    values : ArraySpec
        One row per segment.
    offsets : ArraySpec
        CSR segment pointer of length ``S + 1``.
    num_rows : int or None, optional
        Number of output rows (``offsets[-1]``).

    Raises
    ------
    TypeError
        If ``offsets`` is not int32/int64.
    ValueError
        If shapes, ``num_rows`` or devices are inconsistent.
    """
    if values.ndim < 1:
        raise ValueError("gather_csr: values must have at least 1 dimension")
    if offsets.dtype not in INDEX_DTYPES:
        raise TypeError(f"gather_csr: offsets must be int32/int64, got {dtype_name(offsets.dtype)}")
    if offsets.ndim != 1 or offsets.shape[0] != values.shape[0] + 1:
        raise ValueError("gather_csr: offsets must be 1-D with length values.shape[0] + 1")
    if not same_device(values, offsets):
        raise ValueError("gather_csr: values and offsets must be on the same device")
    if num_rows is not None and num_rows < 0:
        raise ValueError("gather_csr: num_rows must be >= 0")


SEGMENT_CSR = register(
    OpDef(
        name="segment_csr",
        data_dtypes=CSR_DTYPES["sum"],
        index_dtypes=INDEX_DTYPES,
        abstract_eval=_abstract_eval,
        validate=_validate,
        workspace_bytes=None,
        notes=__doc__ or "",
    )
)

GATHER_CSR = register(
    OpDef(
        name="gather_csr",
        data_dtypes=tuple(DType),  # rows are copied: any dtype, with or without a code
        index_dtypes=INDEX_DTYPES,
        abstract_eval=_abstract_eval,
        validate=_validate_gather,
        workspace_bytes=None,
        notes=__doc__ or "",
    )
)
