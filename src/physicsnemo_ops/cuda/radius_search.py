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

"""Generic CUDA-array frontend for capped three-dimensional radius search."""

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
from physicsnemo_ops.ops.radius_search import (
    RADIUS_SEARCH,
    RADIUS_SEARCH_CSR,
    normalize_shape,
    sample_mode_code,
)


def radius_search(
    points: Any,
    queries: Any,
    radius: float,
    max_neighbors: int,
    *,
    sample: str = "points",
    stream: int | None = None,
) -> tuple[Any, Any]:
    """
    Find capped fixed-radius neighborhoods in generic CUDA arrays.

    Parameters
    ----------
    points : array-like (CUDA)
        Float32 reference points, shape (N, 3) or (B, N, 3).
    queries : array-like (CUDA)
        Float32 queries with matching batch structure.
    radius : float
        Positive finite search radius.
    max_neighbors : int
        Positive fixed output capacity per query.
    sample : str, optional
        ``"points"`` (default) or ``"volume"``; how the subset is chosen when
        more than ``max_neighbors`` qualify.
    stream : int, optional
        Raw cudaStream_t handle. Defaults to the producing provider's current
        stream.

    Returns
    -------
    indices : array-like (CUDA)
        Int32 point indices with shape (..., Q, max_neighbors).
    counts : array-like (CUDA)
        Int32 valid-prefix lengths with shape (..., Q).

    Notes
    -----
    Outputs and scratch storage use the points provider's allocator. Neighbor
    order is unspecified; when more than ``max_neighbors`` points qualify, the
    result is a pseudo-random sample of them.
    """
    launch_stream = stream if stream is not None else resolve_stream(points)
    point_view = as_device_view(points, launch_stream)
    query_view = as_device_view(queries, launch_stream)
    RADIUS_SEARCH.validate(point_view, query_view, radius, max_neighbors, sample)
    if not _backend.enabled() or point_view.shape[-1] != 3:
        from physicsnemo_ops.torch import radius_search as torch_radius

        from . import _via_torch

        return _via_torch.call(  # type: ignore[no-any-return]
            lambda p, q: torch_radius(p, q, radius, max_neighbors, sample=sample),
            (points, queries),
            stream=launch_stream,
        )

    output_specs = RADIUS_SEARCH.abstract_eval(query_view.shape, max_neighbors)
    (indices_shape, indices_dtype), (counts_shape, counts_dtype) = output_specs

    batch_size, num_points, _ = normalize_shape(point_view.shape)
    _, num_queries, _ = normalize_shape(query_view.shape)
    device = point_view.device_id
    workspace_size = RADIUS_SEARCH.workspace_bytes
    if workspace_size is None:
        raise RuntimeError("radius_search: the backend workspace query is unavailable")
    workspace_bytes = workspace_size(batch_size, num_points, num_queries, point_view.device_id)

    with launch_on(points, launch_stream):
        indices = allocate_like(points, indices_shape, indices_dtype)
        counts = allocate_like(points, counts_shape, counts_dtype)
        index_view = as_device_view(indices, launch_stream)
        count_view = as_device_view(counts, launch_stream)
        workspace = allocate_workspace_like(points, workspace_bytes)
        workspace_view = as_device_view(workspace, launch_stream)

        _C.radius_search_fwd(
            index_view.ptr,
            count_view.ptr,
            point_view.ptr,
            query_view.ptr,
            batch_size,
            num_points,
            num_queries,
            float(radius),
            max_neighbors,
            workspace_view.ptr if workspace_bytes else 0,
            workspace_bytes,
            launch_stream,
            device,
            sample_mode_code(sample),
        )
    return indices, counts


def radius_search_csr(
    points: Any,
    queries: Any,
    radius: float,
    *,
    stream: int | None = None,
) -> tuple[Any, Any]:
    """
    Find all points within ``radius`` of every query, returned in CSR layout.

    Parameters
    ----------
    points : array-like (CUDA)
        Reference points, shape ``(N, 3)`` or ``(B, N, 3)`` float32; any object
        exposing ``__cuda_array_interface__`` or ``__dlpack__``.
    queries : array-like (CUDA)
        Query points, shape ``(Q, 3)`` or ``(B, Q, 3)`` float32, matching batch
        structure.
    radius : float
        Positive finite search radius. Boundary points are included.
    stream : int, optional
        Raw cudaStream_t handle to launch on. Defaults to the producing
        framework's current stream.

    Returns
    -------
    indices : array-like (CUDA)
        Int32 ``(E,)`` flat point indices ``b * N + p``.
    offsets : array-like (CUDA)
        Int32 ``(B * Q + 1,)`` monotone CSR offsets.

    Notes
    -----
    Allocating ``indices`` synchronizes the host once. Runs through the torch
    implementations, so PyTorch must be installed.
    """
    launch_stream = stream if stream is not None else resolve_stream(points)
    point_view = as_device_view(points, launch_stream)
    query_view = as_device_view(queries, launch_stream)
    RADIUS_SEARCH_CSR.validate(point_view, query_view, radius)
    from physicsnemo_ops.torch import radius_search_csr as torch_radius_search_csr

    from . import _via_torch

    return _via_torch.call(  # type: ignore[no-any-return]
        torch_radius_search_csr, (points, queries), float(radius), stream=launch_stream
    )
