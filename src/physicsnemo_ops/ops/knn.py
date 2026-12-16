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
Abstract ``knn`` op definition: exact 3D k-nearest-neighbor search.

    knn(points[*B, N, 3] f32, queries[*B, Q, 3] f32, k)
        -> indices[*B, Q, k] i32, dists[*B, Q, k] f32 (squared)

Notes
-----
Semantics shared by all frontends:

* Exact (not approximate) search. Indices ascend by distance, ties broken
  by lowest index — deterministic. ``N < k`` pads with ``-1`` / ``+inf``.
* Any ``k >= 1``. The backend serves ``k`` up to its own limit
  (`backend_max_k`); larger ``k`` runs on the other implementations.
* Leading batch dims (shared by both clouds) are independent point clouds;
  indices are local to their cloud.
* Discrete and non-differentiable: forward-only in every frontend.
"""

from __future__ import annotations

from physicsnemo_ops._core.array import ArraySpec, same_device
from physicsnemo_ops._core.dtypes import DType, dtype_name
from physicsnemo_ops._core.registry import OpDef, register

_max_k: int | None = None


def backend_max_k() -> int:
    """
    Return the largest ``k`` the backend serves.

    Read once (the torch frontend calls this at import, because its dispatch
    check also runs while torch.compile traces).

    Returns
    -------
    int
        The backend's limit; 0 without the backend.
    """
    global _max_k
    from physicsnemo_ops import _backend

    if _max_k is None:
        module = _backend._load()
        # A backend that reports no limit is not used for kNN.
        _max_k = 0 if module is None else int(getattr(module, "knn_max_k", 0))
    return _max_k


def _validate(points: ArraySpec, queries: ArraySpec, k: int) -> None:
    """
    Validate kNN arguments.

    Parameters
    ----------
    points : ArraySpec
        Reference points, shape ``(*batch, N, 3)`` float32.
    queries : ArraySpec
        Query points, shape ``(*batch, Q, 3)`` float32, same batch shape and
        device.
    k : int
        Neighbor count, ``>= 1``.

    Raises
    ------
    TypeError
        If dtypes or ``k``'s type are unsupported.
    ValueError
        If shapes, devices, contiguity, or ``k``'s range are invalid.
    """
    if (
        points.ndim < 2
        or queries.ndim < 2
        or points.shape[-1] < 1
        or points.shape[-1] != queries.shape[-1]
    ):
        raise ValueError(
            "knn: expected points [*batch, N, D] and queries [*batch, Q, D] with D >= 1"
        )
    if tuple(points.shape[:-2]) != tuple(queries.shape[:-2]):
        raise ValueError(
            f"knn: points and queries must share the batch shape, got {tuple(points.shape[:-2])} "
            f"and {tuple(queries.shape[:-2])}"
        )
    if points.dtype != DType.FLOAT32 or queries.dtype != DType.FLOAT32:
        raise TypeError(
            f"knn: points and queries must be float32, got {dtype_name(points.dtype)} and {dtype_name(queries.dtype)}"
        )
    if not same_device(points, queries):
        raise ValueError("knn: points and queries must be on the same device")
    if not isinstance(k, int) or isinstance(k, bool):
        raise TypeError("knn: k must be an int")
    if k < 1:
        raise ValueError("knn: k must be >= 1")
    if not points.is_c_contiguous() or not queries.is_c_contiguous():
        raise ValueError("knn: inputs must be C-contiguous")


def _abstract_eval(
    queries_shape: tuple[int, ...], k: int
) -> tuple[tuple[tuple[int, ...], DType], tuple[tuple[int, ...], DType]]:
    """
    Compute kNN output shapes and dtypes.

    Parameters
    ----------
    queries_shape : tuple of int
        Shape of ``queries``, ``(*batch, Q, 3)``.
    k : int
        Neighbor count.

    Returns
    -------
    tuple
        ``(((*batch, Q, k), INT32), ((*batch, Q, k), FLOAT32))``.
    """
    out = (*queries_shape[:-1], k)
    return (out, DType.INT32), (out, DType.FLOAT32)


def _workspace_bytes(num_points: int, num_queries: int, batch: int = 1) -> int:
    """
    Compute the kNN workspace size.

    Parameters
    ----------
    num_points : int
        Number of reference points per cloud.
    num_queries : int
        Number of queries per cloud.
    batch : int, optional
        Number of independent clouds.

    Returns
    -------
    int
        Required workspace bytes (a pure function of the shapes).
    """
    from physicsnemo_ops import _C

    return int(_C.knn_workspace_size(num_points, num_queries, batch))


KNN = register(
    OpDef(
        name="knn",
        data_dtypes=(DType.FLOAT32,),
        index_dtypes=(DType.INT32,),
        abstract_eval=_abstract_eval,
        validate=_validate,
        workspace_bytes=_workspace_bytes,
        notes=__doc__ or "",
    )
)
