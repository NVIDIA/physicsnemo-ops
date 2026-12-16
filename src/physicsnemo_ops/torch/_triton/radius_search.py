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
Triton radius search: every point within ``radius`` of each query, using a grid.

The grid's cells are at least ``radius`` wide, so every hit of a query lies
in the query's cell or one of its 26 neighbours. One program handles one
query:

1. Find the query's cell.
2. Test every point of the 3 x 3 x 3 block of cells around it: a hit has
   squared distance ``<= r * r`` (float32).
3. Count the hits and keep K of them.

A query with at most K hits keeps all of them. A query with more ("saturated")
keeps a uniform random K by reservoir sampling: the first K hits fill the
row, and hit number ``t`` after that replaces a random slot with probability
``K / t``. Each query draws from its own small random-number stream, so results
repeat from call to call. Rows are sorted into index order afterwards.

Reservoir sampling follows the density of the points, which is the
``"points"`` sample mode. For ``"volume"``, saturated queries are re-run
through the native implementation.
"""

from __future__ import annotations

import triton
import triton.language as tl

import torch

from .. import _radius_search_native as native
from . import grid as grid_mod
from .grid import cell_coord, cell_points, is_finite, load_xyz


@triton.jit
def _next_random(state):
    """
    Advance a xorshift32 random-number state by one step.

    Parameters
    ----------
    state : uint32
        The current state; never zero.

    Returns
    -------
    uint32
        The next state, which is also the next random number.
    """
    state = state ^ (state << 13)
    state = state ^ (state >> 17)
    state = state ^ (state << 5)
    return state


@triton.jit
def _radius_kernel(
    queries_ptr,
    points_ptr,  # grid.sorted_points
    order_ptr,  # grid.order
    cell_start_ptr,  # grid.cell_start
    out_index_ptr,  # (Q, K) int32: the kept hits
    out_count_ptr,  # (Q,) int32: the total number of hits (may exceed K)
    ox,
    oy,
    oz,
    cell,
    nx,
    ny,
    nz,
    radius_sq,
    k,
    seed,  # even int32: makes each launch's random streams differ
):
    """Count the hits of query ``program_id(0)`` and keep K of them."""
    q = tl.program_id(0).to(tl.int64)  # q * k must not wrap in 32 bits
    qx, qy, qz = load_xyz(queries_ptr, q)
    found = 0
    # This query's random-number state: odd, so never zero.
    state = ((q * 2 + 1) ^ seed).to(tl.uint32)
    if is_finite(qx, qy, qz):  # a NaN / inf query hits nothing
        # 1. The query's cell.
        cx = cell_coord(qx, ox, cell)
        cy = cell_coord(qy, oy, cell)
        cz = cell_coord(qz, oz, cell)
        # 2. The 3 x 3 x 3 block around it, clipped to the grid.
        for ix in range(tl.maximum(cx - 1, 0), tl.minimum(cx + 1, nx - 1) + 1):
            for iy in range(tl.maximum(cy - 1, 0), tl.minimum(cy + 1, ny - 1) + 1):
                for iz in range(tl.maximum(cz - 1, 0), tl.minimum(cz + 1, nz - 1) + 1):
                    first, last = cell_points(cell_start_ptr, ix, iy, iz, ny, nz)
                    for p in range(first, last):
                        px, py, pz = load_xyz(points_ptr, p)
                        dx, dy, dz = px - qx, py - qy, pz - qz
                        if dx * dx + dy * dy + dz * dz <= radius_sq:
                            # 3. The first K hits fill the row. A later hit takes a
                            #    random slot among all hits so far, and is kept only
                            #    if that slot is one of the K.
                            slot = found
                            if found >= k:
                                state = _next_random(state)
                                draw = (state >> 1).to(tl.int32)  # 31 random bits, >= 0
                                slot = draw % (found + 1)
                            if slot < k:
                                tl.store(out_index_ptr + q * k + slot, tl.load(order_ptr + p))
                            found += 1
    tl.store(out_count_ptr + q, found)


def radius_search(
    points: torch.Tensor,
    queries: torch.Tensor,
    radius: float,
    max_neighbors: int,
    sample_mode: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run the search on batched, contiguous CUDA inputs.

    Parameters
    ----------
    points : torch.Tensor
        ``(B, N, 3)`` float32.
    queries : torch.Tensor
        ``(B, Q, 3)`` float32.
    radius : float
        Positive finite radius.
    max_neighbors : int
        Output capacity K.
    sample_mode : int
        0 (points) or 1 (volume): how saturated queries pick their K.

    Returns
    -------
    indices : torch.Tensor
        ``(B, Q, K)`` int32; entries past ``counts`` are 0.
    counts : torch.Tensor
        ``(B, Q)`` int32, ``min(hits, K)``.
    """
    b, n, q = points.shape[0], points.shape[1], queries.shape[1]
    k = max_neighbors
    device = points.device
    indices = torch.zeros(b, q, k, dtype=torch.int32, device=device)
    counts = torch.zeros(b, q, dtype=torch.int32, device=device)
    if n == 0 or q == 0:
        return indices, counts
    radius_sq = float(torch.tensor(radius, dtype=torch.float32) ** 2)
    generator = torch.Generator(device=device).manual_seed(native._SEED)
    for c in range(b):
        g = grid_mod.build(points[c], cell=float(radius))
        if g.order.numel() == 0:
            continue
        hits = torch.empty(q, k, dtype=torch.int32, device=device)
        total = torch.empty(q, dtype=torch.int32, device=device)
        ox, oy, oz = g.origin.tolist()
        _radius_kernel[(q,)](
            queries[c],
            g.sorted_points,
            g.order,
            g.cell_start,
            hits,
            total,
            ox,
            oy,
            oz,
            g.cell,
            *g.dims,
            radius_sq,
            k,
            2 * (native._SEED + c),
            enable_fp_fusion=False,
        )
        # The kept hits in index order, then zero padding.
        valid = torch.arange(k, device=device)[None, :] < total[:, None]
        sorted_hits = torch.sort(torch.where(valid, hits, torch.iinfo(torch.int32).max), 1).values
        indices[c] = torch.where(valid, sorted_hits, 0)
        counts[c] = total.clamp(max=k)
        if sample_mode == 0:
            continue
        # Volume mode: saturated rows go to the native sampler.
        saturated = torch.nonzero(total > k).squeeze(1)
        chunk = max(1, native.CHUNK_PAIRS // n)
        for lo in range(0, saturated.numel(), chunk):
            rows = saturated[lo : lo + chunk]
            indices[c, rows], counts[c, rows] = native.search_rows(
                points[c], queries[c, rows], radius, k, sample_mode, generator
            )
    return indices, counts


@triton.jit
def _csr_count_kernel(
    queries_ptr,
    points_ptr,
    cell_start_ptr,
    out_count_ptr,
    ox,
    oy,
    oz,
    cell,
    nx,
    ny,
    nz,
    radius_sq,
):
    """Count all hits of query ``program_id(0)`` within ``radius_sq``."""
    q = tl.program_id(0).to(tl.int64)
    qx, qy, qz = load_xyz(queries_ptr, q)
    found = 0
    if is_finite(qx, qy, qz):
        cx = cell_coord(qx, ox, cell)
        cy = cell_coord(qy, oy, cell)
        cz = cell_coord(qz, oz, cell)
        for ix in range(tl.maximum(cx - 1, 0), tl.minimum(cx + 1, nx - 1) + 1):
            for iy in range(tl.maximum(cy - 1, 0), tl.minimum(cy + 1, ny - 1) + 1):
                for iz in range(tl.maximum(cz - 1, 0), tl.minimum(cz + 1, nz - 1) + 1):
                    first, last = cell_points(cell_start_ptr, ix, iy, iz, ny, nz)
                    for p in range(first, last):
                        px, py, pz = load_xyz(points_ptr, p)
                        dx, dy, dz = px - qx, py - qy, pz - qz
                        if dx * dx + dy * dy + dz * dz <= radius_sq:
                            found += 1
    tl.store(out_count_ptr + q, found)


@triton.jit
def _csr_fill_kernel(
    queries_ptr,
    points_ptr,
    order_ptr,
    cell_start_ptr,
    offsets_ptr,
    out_index_ptr,
    point_offset,
    ox,
    oy,
    oz,
    cell,
    nx,
    ny,
    nz,
    radius_sq,
):
    """Write all hits of query ``program_id(0)`` into its CSR slice."""
    q = tl.program_id(0).to(tl.int64)
    pos = tl.load(offsets_ptr + q).to(tl.int64)
    end = tl.load(offsets_ptr + q + 1).to(tl.int64)
    if pos == end:
        return
    qx, qy, qz = load_xyz(queries_ptr, q)
    cx = cell_coord(qx, ox, cell)
    cy = cell_coord(qy, oy, cell)
    cz = cell_coord(qz, oz, cell)
    for ix in range(tl.maximum(cx - 1, 0), tl.minimum(cx + 1, nx - 1) + 1):
        for iy in range(tl.maximum(cy - 1, 0), tl.minimum(cy + 1, ny - 1) + 1):
            for iz in range(tl.maximum(cz - 1, 0), tl.minimum(cz + 1, nz - 1) + 1):
                first, last = cell_points(cell_start_ptr, ix, iy, iz, ny, nz)
                for p in range(first, last):
                    px, py, pz = load_xyz(points_ptr, p)
                    dx, dy, dz = px - qx, py - qy, pz - qz
                    if dx * dx + dy * dy + dz * dz <= radius_sq:
                        tl.store(out_index_ptr + pos, tl.load(order_ptr + p) + point_offset)
                        pos += 1


def radius_search_csr(
    points: torch.Tensor,
    queries: torch.Tensor,
    radius: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run unbounded 2-pass grid radius search on batched, contiguous CUDA inputs.

    Parameters
    ----------
    points : torch.Tensor
        ``(B, N, 3)`` float32.
    queries : torch.Tensor
        ``(B, Q, 3)`` float32.
    radius : float
        Positive finite radius.

    Returns
    -------
    indices : torch.Tensor
        ``(E,)`` int32 flat point indices ``b * N + p``.
    offsets : torch.Tensor
        ``(B * Q + 1,)`` int32 monotone CSR offsets.
    """
    b, n, q = points.shape[0], points.shape[1], queries.shape[1]
    device = points.device
    offsets = torch.zeros(b * q + 1, dtype=torch.int32, device=device)
    if b == 0 or n == 0 or q == 0:
        return torch.empty(0, dtype=torch.int32, device=device), offsets

    radius_sq = float(torch.tensor(radius, dtype=torch.float32) ** 2)
    counts = torch.zeros(b * q, dtype=torch.int32, device=device)
    grids: list[grid_mod.Grid | None] = []
    for c in range(b):
        g = grid_mod.build(points[c], cell=float(radius))
        if g.order.numel() == 0:
            grids.append(None)
            continue
        grids.append(g)
        ox, oy, oz = g.origin.tolist()
        _csr_count_kernel[(q,)](
            queries[c],
            g.sorted_points,
            g.cell_start,
            counts[c * q : (c + 1) * q],
            ox,
            oy,
            oz,
            g.cell,
            *g.dims,
            radius_sq,
            enable_fp_fusion=False,
        )

    torch.cumsum(counts, 0, out=offsets[1:])
    total_edges = int(offsets[-1].item())
    indices = torch.empty(total_edges, dtype=torch.int32, device=device)
    if total_edges == 0:
        return indices, offsets

    for c, grid_obj in enumerate(grids):
        if grid_obj is None:
            continue
        ox, oy, oz = grid_obj.origin.tolist()
        _csr_fill_kernel[(q,)](
            queries[c],
            grid_obj.sorted_points,
            grid_obj.order,
            grid_obj.cell_start,
            offsets[c * q : (c + 1) * q + 1],
            indices,
            c * n,
            ox,
            oy,
            oz,
            grid_obj.cell,
            *grid_obj.dims,
            radius_sq,
            enable_fp_fusion=False,
        )
    return indices, offsets
