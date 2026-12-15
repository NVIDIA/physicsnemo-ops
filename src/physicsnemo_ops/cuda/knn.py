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

"""Generic CUDA frontend for exact 3D k-nearest-neighbor search."""

from __future__ import annotations

from typing import Any

from physicsnemo_ops import _C, _backend
from physicsnemo_ops._core import (
    allocate_like,
    allocate_workspace_like,
    as_device_view,
    launch_on,
    resolve_stream,
)
from physicsnemo_ops._core.dtypes import DType
from physicsnemo_ops.ops.knn import KNN, backend_max_k


def knn(points: Any, queries: Any, k: int, *, stream: int | None = None) -> tuple[Any, Any]:
    """
    Find the k nearest reference points to every query (exact, 3D float32).

    Parameters
    ----------
    points : array-like (CUDA)
        Reference points, shape ``(*batch, N, 3)`` float32; any object
        exposing ``__cuda_array_interface__`` or ``__dlpack__``.
    queries : array-like (CUDA)
        Query points, shape ``(*batch, Q, 3)`` float32, same batch shape.
    k : int
        Neighbor count, ``k >= 1``. The backend serves ``k`` up to its limit;
        larger ``k`` runs through the torch implementations.
    stream : int, optional
        Raw cudaStream_t handle to launch on. Defaults to the producing
        framework's current stream.

    Returns
    -------
    indices : array-like (CUDA)
        Int32 ``[*batch, Q, k]`` neighbor indices sorted ascending by
        distance (ties by lowest index; ``-1`` padding when ``N < k``).
    dists : array-like (CUDA)
        Float32 ``[*batch, Q, k]`` SQUARED distances (``+inf`` padding).
    """
    launch_stream = stream if stream is not None else resolve_stream(points)
    pts = as_device_view(points, launch_stream)
    qry = as_device_view(queries, launch_stream)
    KNN.validate(pts, qry, k)
    if pts.shape[-1] != 3:
        raise ValueError("knn: CUDA frontend currently supports D == 3 only")
    if not _backend.enabled() or k > backend_max_k():
        from physicsnemo_ops.torch import knn as torch_knn

        from . import _via_torch

        return _via_torch.call(torch_knn, (points, queries), k, stream=launch_stream)  # type: ignore[no-any-return]

    n, q = pts.shape[-2], qry.shape[-2]
    batch_shape = tuple(pts.shape[:-2])
    n_batch = 1
    for dim in batch_shape:
        n_batch *= dim
    out_shape = (*batch_shape, q, k)
    workspace_bytes = _C.knn_workspace_size(n, q, n_batch)
    with launch_on(points, launch_stream):
        indices = allocate_like(points, out_shape, DType.INT32)
        dists = allocate_like(points, out_shape, DType.FLOAT32)
        workspace = allocate_workspace_like(points, workspace_bytes)
        _C.knn_fwd(
            as_device_view(indices, launch_stream).ptr,
            as_device_view(dists, launch_stream).ptr,
            pts.ptr,
            qry.ptr,
            n,
            q,
            k,
            as_device_view(workspace, launch_stream).ptr if workspace_bytes else 0,
            workspace_bytes,
            launch_stream,
            pts.device_id,  # launch on the GPU `points` lives on (-1 = current)
            batch=n_batch,
        )
    return indices, dists
