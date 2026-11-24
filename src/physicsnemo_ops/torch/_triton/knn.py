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
Triton kNN: the exact k nearest neighbours of every query, using a grid.

One program handles one query:

1. Find the query's cell ``(cx, cy, cz)``.
2. Visit the cells ring by ring. Ring ``r`` is the cells whose Chebyshev
   distance from the query's cell is exactly ``r`` (ring 0 is the cell
   itself, ring 1 the 26 around it, ...). Every point in a visited cell is
   offered to the query's list of the k best so far.
3. After ring ``r``, every point not seen yet is in a cell at least ``r + 1``
   steps away, so at least ``r * cell`` from the query. Stop when the k-th
   best is closer than that, or when the whole grid has been visited.
4. Write the k best, nearest first.

The k best are two small blocks, squared distances and point indices, in no
particular order. A new point replaces the current worst entry when it beats
it. "Worse" means farther, or equally far with a higher index, so equal
distances keep the lower index. An empty slot is ``(+inf, _NO_INDEX)``: worse
than any point.
"""

from __future__ import annotations

import triton
import triton.language as tl

import torch

from . import grid as grid_mod
from .grid import cell_coord, cell_points, is_finite, load_xyz

# The index of an empty slot: larger than any point index.
_NO_INDEX = tl.constexpr(0x7FFFFFFF)


@triton.jit
def _knn_kernel(
    queries_ptr,
    points_ptr,  # grid.sorted_points
    order_ptr,  # grid.order
    cell_start_ptr,  # grid.cell_start
    out_index_ptr,  # (Q, k) int32, pre-filled with -1
    out_dist_ptr,  # (Q, k) float32, pre-filled with +inf
    ox,
    oy,
    oz,
    cell,
    nx,
    ny,
    nz,
    k,
    KP: tl.constexpr,  # k rounded up to a power of two (Triton block size)
):
    """Find the k nearest points of query ``program_id(0)``."""
    q = tl.program_id(0).to(tl.int64)  # q * k must not wrap in 32 bits
    qx, qy, qz = load_xyz(queries_ptr, q)

    # The k best so far. The block has KP >= k slots; the extra slots hold
    # -inf, which is never the worst, so they are never replaced.
    slot = tl.arange(0, KP)
    best_d2 = tl.where(slot < k, float("inf"), float("-inf")).to(tl.float32)
    best_index = tl.where(slot < k, _NO_INDEX, _NO_INDEX).to(tl.int32)

    if is_finite(qx, qy, qz):  # a NaN / inf query has no neighbours
        # 1. The query's cell. A query outside the grid uses the nearest grid
        #    cell: cells r + 1 steps from it are still at least r * cell away.
        cx = tl.minimum(tl.maximum(cell_coord(qx, ox, cell), 0), nx - 1)
        cy = tl.minimum(tl.maximum(cell_coord(qy, oy, cell), 0), ny - 1)
        cz = tl.minimum(tl.maximum(cell_coord(qz, oz, cell), 0), nz - 1)
        num_rings = tl.maximum(tl.maximum(nx, ny), nz)

        # 2. Visit ring after ring (rings after `done` are skipped).
        done = 0
        for r in range(0, num_rings):
            if done == 0:
                # Every offset in the cube of side 2r + 1 around the cell...
                for jx in range(0, 2 * r + 1):
                    for jy in range(0, 2 * r + 1):
                        for jz in range(0, 2 * r + 1):
                            ix, iy, iz = cx - r + jx, cy - r + jy, cz - r + jz
                            # ...but only its outer shell (inner cells were seen
                            # already), and only cells inside the grid.
                            ring = tl.maximum(
                                tl.maximum(tl.abs(ix - cx), tl.abs(iy - cy)), tl.abs(iz - cz)
                            )
                            inside = (
                                (ix >= 0)
                                & (ix < nx)
                                & (iy >= 0)
                                & (iy < ny)
                                & (iz >= 0)
                                & (iz < nz)
                            )
                            if (ring == r) & inside:
                                first, last = cell_points(cell_start_ptr, ix, iy, iz, ny, nz)
                                for p in range(first, last):
                                    px, py, pz = load_xyz(points_ptr, p)
                                    dx, dy, dz = px - qx, py - qy, pz - qz
                                    d2 = dx * dx + dy * dy + dz * dz
                                    index = tl.load(order_ptr + p)
                                    # The current worst entry: farthest, then highest index.
                                    worst_d2 = tl.max(best_d2, 0)
                                    worst_index = tl.max(
                                        tl.where(best_d2 == worst_d2, best_index, -1), 0
                                    )
                                    beats = (d2 < worst_d2) | (
                                        (d2 == worst_d2) & (index < worst_index)
                                    )
                                    if (d2 < float("inf")) & beats:
                                        is_worst = (best_d2 == worst_d2) & (
                                            best_index == worst_index
                                        )
                                        target = tl.min(tl.where(is_worst, slot, KP), 0)
                                        best_d2 = tl.where(slot == target, d2, best_d2)
                                        best_index = tl.where(slot == target, index, best_index)

                # 3. Stop when no unseen point can beat the k-th best (an empty
                #    slot is +inf, so this also waits until k points are found).
                reach = r * cell  # unseen points are at least this far
                if tl.max(best_d2, 0) < reach * reach * 0.99999:
                    done = 1

    # 4. Write the k best, nearest first: take the best entry, empty its slot, repeat.
    #    Slots never filled keep the host's (-1, +inf).
    best_d2 = tl.where(slot < k, best_d2, float("inf"))
    for j in range(0, k):
        next_d2 = tl.min(best_d2, 0)
        next_index = tl.min(tl.where(best_d2 == next_d2, best_index, _NO_INDEX), 0)
        if next_d2 < float("inf"):
            tl.store(out_dist_ptr + q * k + j, next_d2)
            tl.store(out_index_ptr + q * k + j, next_index)
        taken = tl.min(tl.where((best_d2 == next_d2) & (best_index == next_index), slot, KP), 0)
        best_d2 = tl.where(slot == taken, float("inf"), best_d2)
        best_index = tl.where(slot == taken, _NO_INDEX, best_index)


def knn(points: torch.Tensor, queries: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact kNN of every cloud in a batch.

    Parameters
    ----------
    points : torch.Tensor
        Contiguous ``(B, N, 3)`` float32.
    queries : torch.Tensor
        Contiguous ``(B, Q, 3)`` float32 on the same device.
    k : int
        Neighbour count.

    Returns
    -------
    indices : torch.Tensor
        ``(B, Q, k)`` int32, local to each cloud; ``-1`` padding.
    dists : torch.Tensor
        ``(B, Q, k)`` float32 squared distances; ``+inf`` padding.
    """
    b, n, q = points.shape[0], points.shape[1], queries.shape[1]
    indices = torch.full((b, q, k), -1, dtype=torch.int32, device=points.device)
    dists = torch.full((b, q, k), float("inf"), device=points.device)
    if n == 0 or q == 0:
        return indices, dists
    for c in range(b):
        g = grid_mod.build(points[c])
        if g.order.numel() == 0:
            continue
        ox, oy, oz = g.origin.tolist()
        _knn_kernel[(q,)](
            queries[c],
            g.sorted_points,
            g.order,
            g.cell_start,
            indices[c],
            dists[c],
            ox,
            oy,
            oz,
            g.cell,
            *g.dims,
            k,
            KP=triton.next_power_of_2(k),
            enable_fp_fusion=False,  # plain float32 arithmetic
        )
    return indices, dists
