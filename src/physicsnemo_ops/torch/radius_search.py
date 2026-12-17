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

"""PyTorch frontend for capped three-dimensional radius search."""

from __future__ import annotations

from typing import cast

from jaxtyping import Float, Int

import torch
from physicsnemo_ops import _C, _backend
from physicsnemo_ops._core.dispatch import Dispatch
from physicsnemo_ops.ops.radius_search import RADIUS_SEARCH, RADIUS_SEARCH_CSR, sample_mode_code

from . import _radius_search_native as _native
from . import _triton
from ._spec import spec, torch_dtype
from .knn import _pad_to_3d


def _validate_and_normalize(
    points: torch.Tensor,
    queries: torch.Tensor,
    radius: float,
    max_neighbors: int,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """
    Validate against the op definition; normalize to ``[B, N, 3]`` and ``[B, Q, 3]``.

    Parameters
    ----------
    points : torch.Tensor
        Reference points.
    queries : torch.Tensor
        Query points.
    radius : float
        Search radius.
    max_neighbors : int
        Output capacity per query.

    Returns
    -------
    points : torch.Tensor
        Contiguous normalized reference points.
    queries : torch.Tensor
        Contiguous normalized query points.
    was_unbatched : bool
        Whether rank-two inputs were supplied.

    Raises
    ------
    TypeError
        If the definition rejects a type.
    ValueError
        If the definition rejects a shape, device, or value.
    """
    RADIUS_SEARCH.validate(spec(points), spec(queries), radius, max_neighbors)
    was_unbatched = points.ndim == 2
    if was_unbatched:
        points = points.unsqueeze(0)
        queries = queries.unsqueeze(0)
    return points.contiguous(), queries.contiguous(), was_unbatched


radius_search_impls = Dispatch("radius_search")


@radius_search_impls.register(
    "backend",
    priority=30,
    supports=lambda points, *_: _backend.enabled() and points.shape[-1] <= 3,
)
def _backend_impl(
    points: torch.Tensor,
    queries: torch.Tensor,
    radius: float,
    max_neighbors: int,
    sample_mode: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run the radius search on the compiled backend (CUDA or CPU).

    Parameters
    ----------
    points : torch.Tensor
        Contiguous ``(B, N, D)`` float32 with ``D <= 3``.
    queries : torch.Tensor
        Contiguous ``(B, Q, D)`` float32, same device, with ``D <= 3``.
    radius : float
        Positive finite search radius.
    max_neighbors : int
        Positive fixed output capacity per query.
    sample_mode : int
        Sample-mode code (see ``sample_mode_code``).

    Returns
    -------
    indices : torch.Tensor
        ``(B, Q, K)`` int32 neighbor indices.
    counts : torch.Tensor
        ``(B, Q)`` int32 valid-prefix lengths.
    """
    points, queries = _pad_to_3d(points, queries)
    batch_size, num_points, _ = points.shape
    num_queries = queries.shape[1]
    indices = torch.empty(
        (batch_size, num_queries, max_neighbors), dtype=torch.int32, device=points.device
    )
    counts = torch.empty((batch_size, num_queries), dtype=torch.int32, device=points.device)
    args = (
        indices.data_ptr(),
        counts.data_ptr(),
        points.data_ptr(),
        queries.data_ptr(),
        batch_size,
        num_points,
        num_queries,
        float(radius),
        max_neighbors,
    )
    if not points.is_cuda:
        _C.radius_search_fwd_cpu(*args, sample_mode)
        return indices, counts
    workspace_bytes = _C.radius_search_workspace_size(
        batch_size, num_points, num_queries, points.device.index
    )
    workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device=points.device)
    _C.radius_search_fwd(
        *args,
        workspace.data_ptr() if workspace_bytes else 0,
        workspace_bytes,
        torch.cuda.current_stream(points.device).cuda_stream,
        points.device.index,
        sample_mode,
    )
    return indices, counts


def _triton_supports(points: torch.Tensor, *_args: object) -> bool:
    """
    Report whether the Triton kernels serve a call.

    Parameters
    ----------
    points : torch.Tensor
        ``(B, N, 3)`` float32.
    *_args : object
        The other arguments (any value is served).

    Returns
    -------
    bool
        On CUDA, with Triton available.
    """
    return points.is_cuda and points.shape[-1] <= 3 and _triton.available()


@radius_search_impls.register("triton", priority=20, supports=_triton_supports, devices=("cuda",))
def _triton_impl(
    points: torch.Tensor,
    queries: torch.Tensor,
    radius: float,
    max_neighbors: int,
    sample_mode: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Search with the Triton kernels (``torch/_triton/radius_search.py``).

    Parameters
    ----------
    points : torch.Tensor
        Contiguous ``(B, N, D)`` float32 on CUDA with ``D <= 3``.
    queries : torch.Tensor
        Contiguous ``(B, Q, D)`` float32 on CUDA with ``D <= 3``.
    radius : float
        Positive finite radius.
    max_neighbors : int
        Output capacity K.
    sample_mode : int
        Sample-mode code.

    Returns
    -------
    indices : torch.Tensor
        ``(B, Q, K)`` int32.
    counts : torch.Tensor
        ``(B, Q)`` int32.
    """
    from ._triton import radius_search as triton_radius

    points, queries = _pad_to_3d(points, queries)
    return triton_radius.radius_search(points, queries, radius, max_neighbors, sample_mode)


# Plain torch (_radius_search_native.py). Not inline: its query-chunk loop
# depends on the sizes; a discrete search gains nothing from fusion.
radius_search_impls.register("native", priority=10)(_native.radius_search)


def _run(
    points: torch.Tensor,
    queries: torch.Tensor,
    radius: float,
    max_neighbors: int,
    sample_mode: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Validate a call and run the selected implementation.

    Parameters
    ----------
    points : torch.Tensor
        Float32 reference points, unbatched or batched.
    queries : torch.Tensor
        Float32 queries with matching batch structure and device.
    radius : float
        Positive finite search radius.
    max_neighbors : int
        Positive fixed output capacity per query.
    sample_mode : int
        Sample-mode code (see ``sample_mode_code``).

    Returns
    -------
    indices : torch.Tensor
        Int32 neighbor indices.
    counts : torch.Tensor
        Int32 valid-prefix lengths.
    """
    points, queries, was_unbatched = _validate_and_normalize(points, queries, radius, max_neighbors)
    indices, counts = radius_search_impls(points, queries, radius, max_neighbors, sample_mode)
    if was_unbatched:
        return indices.squeeze(0), counts.squeeze(0)
    return indices, counts


@torch.library.custom_op("physicsnemo_ops::radius_search", mutates_args=(), device_types="cuda")
def _radius_search_op(
    points: torch.Tensor,
    queries: torch.Tensor,
    radius: float,
    max_neighbors: int,
    sample_mode: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run the CUDA capped radius-search custom operator.

    Parameters
    ----------
    points : torch.Tensor
        Float32 reference points, unbatched or batched.
    queries : torch.Tensor
        Float32 queries with matching batch structure and device.
    radius : float
        Positive finite search radius.
    max_neighbors : int
        Positive fixed output capacity per query.
    sample_mode : int
        Sample-mode code (see ``sample_mode_code``).

    Returns
    -------
    indices : torch.Tensor
        Int32 neighbor indices.
    counts : torch.Tensor
        Int32 valid-prefix lengths.
    """
    return _run(points, queries, radius, max_neighbors, sample_mode)


@_radius_search_op.register_kernel("cpu")
def _(
    points: torch.Tensor,
    queries: torch.Tensor,
    radius: float,
    max_neighbors: int,
    sample_mode: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run radius search on CPU (the dispatch table picks the implementation)."""
    return _run(points, queries, radius, max_neighbors, sample_mode)


@_radius_search_op.register_fake
def _(
    points: torch.Tensor,
    queries: torch.Tensor,
    radius: float,
    max_neighbors: int,
    sample_mode: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Infer output tensors for fake mode and torch.compile."""
    del points, radius, sample_mode
    (indices_shape, indices_dtype), (counts_shape, counts_dtype) = RADIUS_SEARCH.abstract_eval(
        tuple(queries.shape), max_neighbors
    )
    indices = queries.new_empty(indices_shape, dtype=torch_dtype(indices_dtype))
    counts = queries.new_empty(counts_shape, dtype=torch_dtype(counts_dtype))
    return indices, counts


@_radius_search_op.register_vmap
def _(info, in_dims, points, queries, radius, max_neighbors, sample_mode):
    """Batch independent point clouds along a leading vmap dimension."""
    point_dim, query_dim, _, _, _ = in_dims
    if point_dim is None and query_dim is None:
        return (
            _radius_search_op(points, queries, radius, max_neighbors, sample_mode),
            (None, None),
        )
    if point_dim is None:
        points = points.unsqueeze(0).expand(info.batch_size, *points.shape)
    else:
        points = points.movedim(point_dim, 0)
    if query_dim is None:
        queries = queries.unsqueeze(0).expand(info.batch_size, *queries.shape)
    else:
        queries = queries.movedim(query_dim, 0)
    if points.ndim != 3 or queries.ndim != 3:
        raise NotImplementedError(
            "radius_search vmap currently supports unbatched point clouds only"
        )
    outputs = _radius_search_op(
        points.contiguous(), queries.contiguous(), radius, max_neighbors, sample_mode
    )
    return outputs, (0, 0)


def radius_search(
    points: Float[torch.Tensor, "*batch n_points 3"],
    queries: Float[torch.Tensor, "*batch n_queries 3"],
    radius: float,
    max_neighbors: int,
    *,
    sample: str = "points",
) -> tuple[
    Int[torch.Tensor, "*batch n_queries max_neighbors"],
    Int[torch.Tensor, "*batch n_queries"],
]:
    """
    Find up to max_neighbors points within radius of every query.

    Parameters
    ----------
    points : Float[torch.Tensor, "*batch n_points 3"]
        Reference point cloud, float32, unbatched or batched.
    queries : Float[torch.Tensor, "*batch n_queries 3"]
        Query point cloud with the same batch structure and device.
    radius : float
        Positive finite radius. Points exactly on the boundary are included.
    max_neighbors : int
        Fixed output capacity per query.
    sample : str, optional
        How the subset is chosen when more than ``max_neighbors`` qualify:
        ``"points"`` (default) draws every qualifying point with equal
        probability, following the input density; ``"volume"`` spreads the
        picks over the ball's volume regardless of where the points pile up.

    Returns
    -------
    indices : Int[torch.Tensor, "*batch n_queries max_neighbors"]
        Point indices. Only the prefix selected by counts is valid.
    counts : Int[torch.Tensor, "*batch n_queries"]
        Valid prefix length per query, saturated at max_neighbors.

    Notes
    -----
    Neighbor order is unspecified; when more than ``max_neighbors`` points qualify,
    the result is a pseudo-random sample of them chosen per ``sample``, not the
    first or the closest ``max_neighbors``. Selection is discrete and
    non-differentiable.
    """
    return cast(
        tuple[torch.Tensor, torch.Tensor],
        _radius_search_op(points, queries, radius, max_neighbors, sample_mode_code(sample)),
    )


# ------------------------------------------------------- radius_search_csr


def _validate_and_normalize_csr(
    points: torch.Tensor,
    queries: torch.Tensor,
    radius: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Validate against ``RADIUS_SEARCH_CSR`` and normalize to ``[B, N, D]`` / ``[B, Q, D]``.

    Parameters
    ----------
    points : torch.Tensor
        Reference points.
    queries : torch.Tensor
        Query points.
    radius : float
        Search radius.

    Returns
    -------
    points : torch.Tensor
        Contiguous ``(B, N, D)`` reference points.
    queries : torch.Tensor
        Contiguous ``(B, Q, D)`` query points.
    """
    RADIUS_SEARCH_CSR.validate(spec(points), spec(queries), radius)
    if points.ndim == 2:
        return points.unsqueeze(0).contiguous(), queries.unsqueeze(0).contiguous()
    return points.contiguous(), queries.contiguous()


radius_search_csr_impls = Dispatch("radius_search_csr")


def _backend_csr_supports(points: torch.Tensor, queries: torch.Tensor, radius: float) -> bool:
    """
    Report whether the compiled backend exports ``radius_search_csr``.

    Parameters
    ----------
    points : torch.Tensor
        ``(B, N, D)`` float32.
    queries : torch.Tensor
        ``(B, Q, D)`` float32.
    radius : float
        Search radius.

    Returns
    -------
    bool
        True for ``D <= 3`` when the backend is enabled and exports
        ``radius_search_csr_count``.
    """
    del queries, radius
    if not _backend.enabled() or points.shape[-1] > 3:
        return False
    mod = _backend._load()
    return mod is not None and hasattr(mod, "radius_search_csr_count")


@radius_search_csr_impls.register("backend", priority=30, supports=_backend_csr_supports)
def _backend_csr_impl(
    points: torch.Tensor, queries: torch.Tensor, radius: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run unbounded CSR radius search on the compiled backend (CUDA or CPU).

    Parameters
    ----------
    points : torch.Tensor
        Contiguous ``(B, N, D)`` float32.
    queries : torch.Tensor
        Contiguous ``(B, Q, D)`` float32.
    radius : float
        Positive finite search radius.

    Returns
    -------
    indices : torch.Tensor
        ``(E,)`` int32 flat point indices.
    offsets : torch.Tensor
        ``(B * Q + 1,)`` int32 CSR offsets.
    """
    points, queries = _pad_to_3d(points, queries)
    batch, num_points, num_queries = points.shape[0], points.shape[1], queries.shape[1]
    device = points.device
    offsets = torch.empty(batch * num_queries + 1, dtype=torch.int32, device=device)
    if not points.is_cuda:
        _C.radius_search_csr_count_cpu(
            offsets.data_ptr(),
            points.data_ptr(),
            queries.data_ptr(),
            batch,
            num_points,
            num_queries,
            radius,
        )
        num_edges = int(offsets[-1].item())
        indices = torch.empty(num_edges, dtype=torch.int32, device=device)
        if num_edges > 0:
            _C.radius_search_csr_fill_cpu(
                indices.data_ptr(),
                offsets.data_ptr(),
                points.data_ptr(),
                queries.data_ptr(),
                batch,
                num_points,
                num_queries,
                num_edges,
                radius,
            )
        return indices, offsets

    device_index = device.index
    stream = torch.cuda.current_stream(device).cuda_stream
    ws_bytes = _C.radius_search_csr_workspace_size(batch, num_points, num_queries, device_index)
    workspace = torch.empty(ws_bytes, dtype=torch.uint8, device=device)
    ws_ptr = workspace.data_ptr() if ws_bytes else 0
    _C.radius_search_csr_count(
        offsets.data_ptr(),
        points.data_ptr(),
        queries.data_ptr(),
        batch,
        num_points,
        num_queries,
        radius,
        ws_ptr,
        ws_bytes,
        stream,
        device_index,
    )
    num_edges = int(offsets[-1].item())
    indices = torch.empty(num_edges, dtype=torch.int32, device=device)
    if num_edges > 0:
        _C.radius_search_csr_fill(
            indices.data_ptr(),
            offsets.data_ptr(),
            points.data_ptr(),
            queries.data_ptr(),
            batch,
            num_points,
            num_queries,
            num_edges,
            radius,
            ws_ptr,
            ws_bytes,
            stream,
            device_index,
        )
    return indices, offsets


def _triton_csr_supports(points: torch.Tensor, queries: torch.Tensor, radius: float) -> bool:
    """
    Report whether the Triton CSR kernel serves a call.

    Parameters
    ----------
    points : torch.Tensor
        ``(B, N, D)`` float32.
    queries : torch.Tensor
        ``(B, Q, D)`` float32.
    radius : float
        Search radius.

    Returns
    -------
    bool
        On CUDA with ``D <= 3``, with Triton available.
    """
    return points.is_cuda and points.shape[-1] <= 3 and _triton.available()


@radius_search_csr_impls.register(
    "triton", priority=20, supports=_triton_csr_supports, devices=("cuda",)
)
def _triton_csr_impl(
    points: torch.Tensor, queries: torch.Tensor, radius: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run unbounded CSR radius search with the Triton grid kernels.

    Parameters
    ----------
    points : torch.Tensor
        Contiguous ``(B, N, D)`` float32 on CUDA.
    queries : torch.Tensor
        Contiguous ``(B, Q, D)`` float32 on CUDA.
    radius : float
        Search radius.

    Returns
    -------
    indices : torch.Tensor
        ``(E,)`` int32 flat point indices.
    offsets : torch.Tensor
        ``(B * Q + 1,)`` int32 CSR offsets.
    """
    from ._triton import radius_search as triton_rs

    points, queries = _pad_to_3d(points, queries)
    return triton_rs.radius_search_csr(points, queries, radius)


@radius_search_csr_impls.register("native", priority=10)
def _native_csr_impl(
    points: torch.Tensor, queries: torch.Tensor, radius: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run unbounded CSR radius search by chunked brute force (any device).

    Parameters
    ----------
    points : torch.Tensor
        Contiguous ``(B, N, D)`` float32.
    queries : torch.Tensor
        Contiguous ``(B, Q, D)`` float32.
    radius : float
        Search radius.

    Returns
    -------
    indices : torch.Tensor
        ``(E,)`` int32 flat point indices.
    offsets : torch.Tensor
        ``(B * Q + 1,)`` int32 CSR offsets.
    """
    return _native.search_csr(points, queries, radius)


def _run_csr(
    points: torch.Tensor, queries: torch.Tensor, radius: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Validate and dispatch an unbounded CSR radius-search call.

    Parameters
    ----------
    points : torch.Tensor
        Reference points, ``(N, D)`` or ``(B, N, D)`` float32.
    queries : torch.Tensor
        Query points, ``(Q, D)`` or ``(B, Q, D)`` float32.
    radius : float
        Positive finite search radius.

    Returns
    -------
    indices : torch.Tensor
        ``(E,)`` int32 flat point indices.
    offsets : torch.Tensor
        ``(B * Q + 1,)`` int32 CSR offsets.
    """
    pts, qry = _validate_and_normalize_csr(points, queries, radius)
    out: tuple[torch.Tensor, torch.Tensor] = radius_search_csr_impls(pts, qry, float(radius))
    return out


@torch.library.custom_op("physicsnemo_ops::radius_search_csr", mutates_args=(), device_types="cuda")
def _radius_search_csr_op(
    points: torch.Tensor, queries: torch.Tensor, radius: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run the CUDA unbounded CSR radius-search custom operator.

    Parameters
    ----------
    points : torch.Tensor
        Float32 reference points, unbatched or batched.
    queries : torch.Tensor
        Float32 queries with matching batch structure and device.
    radius : float
        Positive finite search radius.

    Returns
    -------
    indices : torch.Tensor
        ``(E,)`` int32 flat point indices.
    offsets : torch.Tensor
        ``(B * Q + 1,)`` int32 CSR offsets.
    """
    return _run_csr(points, queries, radius)


@_radius_search_csr_op.register_kernel("cpu")
def _(
    points: torch.Tensor, queries: torch.Tensor, radius: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run unbounded CSR radius search on CPU."""
    return _run_csr(points, queries, radius)


@_radius_search_csr_op.register_fake
def _(
    points: torch.Tensor, queries: torch.Tensor, radius: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Infer output tensors for fake mode and torch.compile."""
    del points, radius
    (_, indices_dtype), (offsets_shape, offsets_dtype) = RADIUS_SEARCH_CSR.abstract_eval(
        tuple(queries.shape)
    )
    num_edges = torch.library.get_ctx().new_dynamic_size()
    return (
        queries.new_empty((num_edges,), dtype=torch_dtype(indices_dtype)),
        queries.new_empty(offsets_shape, dtype=torch_dtype(offsets_dtype)),
    )


def radius_search_csr(
    points: Float[torch.Tensor, "*batch n_points dim"],
    queries: Float[torch.Tensor, "*batch n_queries dim"],
    radius: float,
) -> tuple[Int[torch.Tensor, " n_edges"], Int[torch.Tensor, " n_queries_plus_1"]]:
    """
    Find all points within ``radius`` of every query, returned in CSR layout.

    Parameters
    ----------
    points : Float[torch.Tensor, "*batch n_points dim"]
        Reference point cloud, float32, shape ``(N, D)`` or ``(B, N, D)``.
    queries : Float[torch.Tensor, "*batch n_queries dim"]
        Query point cloud, float32, matching batch structure and device.
    radius : float
        Positive finite radius. Points exactly on the boundary are included.

    Returns
    -------
    indices : Int[torch.Tensor, " n_edges"]
        Int32 flat point indices ``b * N + p`` for every hit.
    offsets : Int[torch.Tensor, " n_queries_plus_1"]
        Int32 monotone CSR offsets of length ``B * Q + 1`` (``Q + 1`` when
        unbatched). Query ``(b, q)`` owns
        ``indices[offsets[b * Q + q] : offsets[b * Q + q + 1]]``.

    Notes
    -----
    Neighbor order within each query's slice is unspecified. Allocating
    ``indices`` requires knowing the total hit count ``E``, which synchronizes
    the host once on CUDA. For a sync-free fixed-capacity search, use
    :func:`radius_search`. Selection is discrete and non-differentiable.
    """
    return cast(
        tuple[torch.Tensor, torch.Tensor],
        _radius_search_csr_op(points, queries, float(radius)),
    )
