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
Abstract ``unique_rows`` / ``lookup_rows`` op definitions.

    unique_rows(rows[N, C], index_bound, sorted)
        -> unique[N, C] (valid prefix), inverse[N], counts[N], n_unique
    lookup_rows(reference[R, C], queries[M, C], index_bound, canonicalize)
        -> indices[M] (int32, -1 = miss)

Notes
-----
Semantics shared by all frontends:

* Rows hold bounded non-negative integers. ``C in [1, 8]`` and
  ``index_bound**C <= 2**63`` are hard requirements: every frontend raises
  ``ValueError`` outside them.
* ``unique_rows`` outputs are VALID-PREFIX: ``unique[:n_unique]`` holds the
  distinct rows (tails are zero) and ``n_unique`` is an int32 scalar on the
  input's device, so output shapes are static. ``inverse`` and ``counts``
  are int32. Every frontend also takes ``trim=True``, which cuts the outputs
  to the exact size after reading the count on the host. ``sorted=True``
  (default) yields lexicographically ascending rows: bit-exact
  ``torch.unique(dim=0)`` parity and cross-call determinism.
  ``sorted=False`` leaves the order unspecified.
* ``rows`` values must lie in ``[0, index_bound)`` (trapped only under
  ``PHYSICSNEMO_OPS_SYNC_DEBUG=1``). ``lookup_rows`` treats out-of-range
  QUERY values as misses (-1), not errors; duplicate reference rows give an
  unspecified pick; ``canonicalize`` sorts each row's values ascending on
  both sides (undirected-edge keys).
* Integer ops: no gradients anywhere by design.
"""

from __future__ import annotations

import functools

from physicsnemo_ops._core.array import ArraySpec
from physicsnemo_ops._core.dtypes import DType, dtype_name, is_int
from physicsnemo_ops._core.registry import OpDef, register

MAX_ROW_WIDTH = 8
KEY_SPACE_LIMIT = 2**63

_ROW_DTYPES = (DType.INT32, DType.INT64)


def key_envelope_ok(index_bound: int, c: int) -> bool:
    """
    Report whether ``(index_bound, c)`` is inside the supported envelope.

    Parameters
    ----------
    index_bound : int
        Exclusive upper bound on row values.
    c : int
        Row width.

    Returns
    -------
    bool
        True when ``1 <= c <= 8`` and ``1 <= index_bound**c <= 2**63``.
    """
    return 1 <= c <= MAX_ROW_WIDTH and index_bound >= 1 and index_bound**c <= KEY_SPACE_LIMIT


def _check_rows(name: str, rows: ArraySpec, index_bound: int) -> None:
    """
    Validate one [N, C] integer row tensor and the supported envelope.

    Parameters
    ----------
    name : str
        Op name used to prefix error messages.
    rows : ArraySpec
        Row tensor to validate.
    index_bound : int
        Exclusive upper bound on row values.

    Raises
    ------
    ValueError
        If the shape, contiguity, or envelope is invalid.
    TypeError
        If the dtype is not int32/int64.
    """
    if rows.ndim != 2:
        raise ValueError(f"{name}: rows must be 2-D [N, C]")
    if rows.dtype not in _ROW_DTYPES:
        raise TypeError(f"{name}: rows must be int32/int64, got {dtype_name(rows.dtype)}")
    if not is_int(index_bound) or index_bound < 1:
        raise ValueError(f"{name}: index_bound must be a positive int")
    if not key_envelope_ok(index_bound, rows.shape[1]):
        raise ValueError(
            f"{name}: C must be in [1, 8] and index_bound**C <= 2**63 "
            f"(got C={rows.shape[1]}, index_bound={index_bound}); use the "
            "framework unique fallback"
        )
    if not rows.is_c_contiguous():
        raise ValueError(f"{name}: inputs must be C-contiguous")


def _unique_abstract_eval(
    rows_shape: tuple[int, ...], rows_dtype: DType, index_dtype: DType = DType.INT32
) -> tuple[tuple[tuple[int, ...], DType], ...]:
    """
    Compute ``unique_rows`` output shapes and dtypes.

    Parameters
    ----------
    rows_shape : tuple of int
        Shape of ``rows``, ``(N, C)``.
    rows_dtype : DType
        Element dtype of ``rows``.
    index_dtype : DType, optional
        Element dtype of ``inverse`` and ``counts``: int32, or int64 for a
        frontend that mirrors its framework's native unique.

    Returns
    -------
    tuple
        ``((unique_shape, rows_dtype), (inverse_shape, index_dtype),
        (counts_shape, index_dtype), (n_unique_shape, INT32))``.
    """
    n = rows_shape[0]
    return (
        (tuple(rows_shape), rows_dtype),
        ((n,), index_dtype),
        ((n,), index_dtype),
        ((1,), DType.INT32),
    )


def _lookup_validate(reference: ArraySpec, queries: ArraySpec, index_bound: int) -> None:
    """
    Validate ``lookup_rows`` arguments.

    Parameters
    ----------
    reference : ArraySpec
        Reference rows, shape ``(R, C)``.
    queries : ArraySpec
        Query rows, shape ``(M, C)``.
    index_bound : int
        Exclusive upper bound on row values.

    Raises
    ------
    ValueError
        If shapes, contiguity, or the envelope are invalid.
    TypeError
        If dtypes are unsupported or mismatched.
    """
    _check_rows("lookup_rows", reference, index_bound)
    _check_rows("lookup_rows", queries, index_bound)
    if queries.shape[1] != reference.shape[1]:
        raise ValueError("lookup_rows: reference and queries must share C")
    if queries.dtype != reference.dtype:
        raise TypeError("lookup_rows: reference and queries must share one dtype")


def _lookup_abstract_eval(
    queries_shape: tuple[int, ...],
) -> tuple[tuple[int, ...], DType]:
    """
    Compute the ``lookup_rows`` output shape and dtype.

    Parameters
    ----------
    queries_shape : tuple of int
        Shape of ``queries``, ``(M, C)``.

    Returns
    -------
    tuple
        ``((M,), INT32)``.
    """
    return (queries_shape[0],), DType.INT32


def _unique_workspace_bytes(n: int, c: int, sorted: bool) -> int:
    """
    Compute the ``unique_rows`` workspace size.

    Parameters
    ----------
    n : int
        Number of rows.
    c : int
        Row width.
    sorted : bool
        Whether sorted output is requested.

    Returns
    -------
    int
        Required workspace bytes.
    """
    from physicsnemo_ops import _C

    return int(_C.unique_rows_workspace_size(n, c, sorted))


def _lookup_workspace_bytes(num_reference: int) -> int:
    """
    Compute the ``lookup_rows`` workspace size.

    Parameters
    ----------
    num_reference : int
        Number of reference rows.

    Returns
    -------
    int
        Required workspace bytes.
    """
    from physicsnemo_ops import _C

    return int(_C.lookup_rows_workspace_size(num_reference))


UNIQUE_ROWS = register(
    OpDef(
        name="unique_rows",
        data_dtypes=_ROW_DTYPES,
        index_dtypes=(DType.INT32, DType.INT64),
        abstract_eval=_unique_abstract_eval,
        validate=functools.partial(_check_rows, "unique_rows"),
        workspace_bytes=_unique_workspace_bytes,
        notes=__doc__ or "",
    )
)

LOOKUP_ROWS = register(
    OpDef(
        name="lookup_rows",
        data_dtypes=_ROW_DTYPES,
        index_dtypes=(DType.INT32, DType.INT64),
        abstract_eval=_lookup_abstract_eval,
        validate=_lookup_validate,
        workspace_bytes=_lookup_workspace_bytes,
        notes=__doc__ or "",
    )
)
