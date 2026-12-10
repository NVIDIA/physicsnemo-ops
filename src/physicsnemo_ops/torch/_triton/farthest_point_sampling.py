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
Farthest-point sampling with Triton.

Both kernels run one program per cloud, with the loop over samples inside the
kernel: each step needs the previous one's result, and programs cannot wait
for each other. Both return the same indices as the plain loop.

``brute`` updates every point's distance at every step. ``grid`` (3-D) sorts
the points into a uniform grid and, per step, only touches the cells the new
sample can change:

* A new sample ``c`` lowers ``min_dist[p]`` only for points nearer to ``c``
  than ``c``'s own ``min_dist``, which is the largest in the cloud. So the
  step walks the cells within that radius of ``c``.
* Each cell stores its bounding box and its largest ``min_dist``. A cell
  whose box is at least that far from ``c`` is skipped. The bound is computed
  with the same float32 operations as the distances, so no skipped point
  would have changed.
* The next sample is the largest of the per-cell maxima.
"""

from __future__ import annotations

from dataclasses import dataclass

import triton
import triton.language as tl

import torch

from .grid import cell_coord, cell_points, load_xyz

# Points per tile of the brute kernel.
_BRUTE_TILE = 1024
# Points per tile inside one cell, and the target points per occupied cell.
_CELL_TILE = 512
# Cells per tile of the scan for the largest per-cell maximum.
_SCAN_TILE = 1024
_WARPS = 8
_NO_INDEX = tl.constexpr(0x7FFFFFFF)


@triton.jit
def _update_tile(points_ptr, min_dist_ptr, idx, mask, cx, cy, cz):
    """
    Lower the distances of one tile of 3-D points to a new sample.

    Parameters
    ----------
    points_ptr : pointer
        Contiguous ``(N, 3)`` float32 points.
    min_dist_ptr : pointer
        ``(N,)`` float32 squared distance to the nearest sample; updated.
    idx : int32 tile
        Point positions.
    mask : bool tile
        Which positions are real.
    cx, cy, cz : float
        The new sample.

    Returns
    -------
    tuple
        ``(largest distance in the tile, lowest position holding it)``;
        the distance is ``-1`` for a tile with no real position.
    """
    dx = tl.load(points_ptr + 3 * idx, mask=mask, other=0.0) - cx
    dy = tl.load(points_ptr + 3 * idx + 1, mask=mask, other=0.0) - cy
    dz = tl.load(points_ptr + 3 * idx + 2, mask=mask, other=0.0) - cz
    old = tl.load(min_dist_ptr + idx, mask=mask, other=-1.0)
    dist = tl.minimum(old, dx * dx + dy * dy + dz * dz)
    tl.store(min_dist_ptr + idx, dist, mask=mask)
    dist = tl.where(mask, dist, -1.0)
    largest = tl.max(dist, 0)
    return largest, tl.min(tl.where(dist == largest, idx, _NO_INDEX), 0)


@triton.jit
def _brute_kernel(
    points_ptr,
    start_ptr,
    min_dist_ptr,
    out_ptr,
    n,
    num_samples,
    DIM: tl.constexpr,
    TILE: tl.constexpr,
):
    """
    Sample one cloud per program, updating every point at every step.

    Parameters
    ----------
    points_ptr : pointer
        Contiguous ``(B, N, DIM)`` float32.
    start_ptr : pointer
        ``(B,)`` int32 initial point index per cloud.
    min_dist_ptr : pointer
        ``(B, N)`` float32 scratch, filled with ``+inf``.
    out_ptr : pointer
        ``(B, num_samples)`` int32 output.
    n : int
        Points per cloud.
    num_samples : int
        Samples per cloud.
    DIM : int
        Coordinates per point.
    TILE : int
        Points per tile.
    """
    cloud = tl.program_id(0).to(tl.int64)
    points = points_ptr + cloud * n * DIM
    min_dist = min_dist_ptr + cloud * n
    out = out_ptr + cloud * num_samples
    offsets = tl.arange(0, TILE)
    current = tl.load(start_ptr + cloud)
    tl.store(out, current)
    for s in range(1, num_samples):
        best = -1.0
        best_idx = 0
        for start in range(0, n, TILE):
            idx = start + offsets
            mask = idx < n
            dist = tl.zeros((TILE,), dtype=tl.float32)
            for axis in tl.static_range(DIM):
                diff = tl.load(points + DIM * idx + axis, mask=mask, other=0.0) - tl.load(
                    points + DIM * current + axis
                )
                dist += diff * diff
            dist = tl.minimum(tl.load(min_dist + idx, mask=mask, other=-1.0), dist)
            tl.store(min_dist + idx, dist, mask=mask)
            dist = tl.where(mask, dist, -1.0)
            largest = tl.max(dist, 0)
            if largest > best:  # strict: the earlier tile wins a tie
                best = largest
                best_idx = tl.min(tl.where(dist == largest, idx, _NO_INDEX), 0)
        current = best_idx
        tl.store(out + s, current)


def brute(
    points: torch.Tensor, num_samples: int, start: torch.Tensor | None = None
) -> torch.Tensor:
    """
    Sample every cloud of a batch by updating all its points at every step.

    Parameters
    ----------
    points : torch.Tensor
        Contiguous ``(B, N, D)`` float32 on CUDA.
    num_samples : int
        Samples per cloud, ``1 <= num_samples <= N``.
    start : torch.Tensor or None, optional
        Contiguous ``(B,)`` int32 or int64 initial index per cloud; None
        starts every cloud at 0.

    Returns
    -------
    torch.Tensor
        ``(B, num_samples)`` int32 indices.
    """
    b, n, dim = points.shape
    out = torch.empty((b, num_samples), dtype=torch.int32, device=points.device)
    if b == 0:
        return out
    start_i32 = (
        torch.zeros(b, dtype=torch.int32, device=points.device)
        if start is None
        else start.to(torch.int32)
    )
    min_dist = torch.full((b, n), float("inf"), device=points.device)
    # enable_fp_fusion=False: a fused multiply-add rounds differently from
    # the plain loop and would change which of two near-equal points wins.
    _brute_kernel[(b,)](
        points,
        start_i32,
        min_dist,
        out,
        n,
        num_samples,
        DIM=dim,
        TILE=_BRUTE_TILE,
        num_warps=_WARPS,
        enable_fp_fusion=False,
    )
    return out


@dataclass
class _Cells:
    """
    One 3-D cloud sorted into a uniform grid, with per-cell bounds.

    Cells are numbered ``c = (ix * ny + iy) * nz + iz``.

    Attributes
    ----------
    origin : list of float
        Corner of cell (0, 0, 0).
    cell : float
        Cell side.
    dims : list of int
        Cells per axis ``[nx, ny, nz]``.
    order : torch.Tensor
        ``(N,)`` int32 original index of each sorted point.
    position : torch.Tensor
        ``(N,)`` int32 sorted position of each original point.
    sorted_points : torch.Tensor
        ``(N, 3)`` float32 points sorted by cell (stable: index order
        inside a cell).
    cell_start : torch.Tensor
        ``(num_cells + 1,)`` int32: cell ``c`` holds sorted points
        ``cell_start[c]`` up to (not including) ``cell_start[c + 1]``.
    box_lo, box_hi : torch.Tensor
        ``(num_cells, 3)`` float32 bounding box of each cell's points.
    cell_max : torch.Tensor
        ``(num_cells,)`` float32 largest ``min_dist`` in each cell: ``+inf``
        to start, ``-inf`` for an empty cell.
    """

    origin: list[float]
    cell: float
    dims: list[int]
    order: torch.Tensor
    position: torch.Tensor
    sorted_points: torch.Tensor
    cell_start: torch.Tensor
    box_lo: torch.Tensor
    box_hi: torch.Tensor
    cell_max: torch.Tensor


def _build_cells(points: torch.Tensor) -> _Cells | None:
    """
    Sort one cloud into cells of about ``_CELL_TILE`` points.

    Parameters
    ----------
    points : torch.Tensor
        ``(N, 3)`` float32 on CUDA, ``N >= 1``.

    Returns
    -------
    _Cells or None
        The grid; None when a coordinate is NaN or inf (no grid exists).
    """
    device = points.device
    n = points.shape[0]
    lo = points.min(0).values
    extent = points.max(0).values - lo
    if not bool(torch.isfinite(extent).all()):
        return None
    # Surfaces leave most cells empty, so shrink the cell until the occupied
    # ones hold about _CELL_TILE points each.
    cell = max(float(extent.max()) / (n / _CELL_TILE) ** (1 / 3), 1e-30)
    for _ in range(12):
        dims = [int(e // cell) + 1 for e in extent.tolist()]
        # The top face rounds into the last cell.
        ijk = torch.minimum(((points - lo) / cell).long(), torch.tensor(dims, device=device) - 1)
        cell_id = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
        num_cells = dims[0] * dims[1] * dims[2]
        occupied = torch.unique(cell_id).numel()
        if n / occupied <= 1.5 * _CELL_TILE or num_cells > 4 * n:
            break
        cell *= 0.7

    cell_id, perm = torch.sort(cell_id, stable=True)
    cell_start = torch.searchsorted(cell_id, torch.arange(num_cells + 1, device=device)).int()
    sorted_points = points[perm].contiguous()
    rows = cell_id[:, None].expand(-1, 3)
    box_lo = torch.full((num_cells, 3), float("inf"), device=device)
    box_hi = torch.full((num_cells, 3), float("-inf"), device=device)
    box_lo.scatter_reduce_(0, rows, sorted_points, "amin")
    box_hi.scatter_reduce_(0, rows, sorted_points, "amax")
    position = torch.empty(n, dtype=torch.int32, device=device)
    position[perm] = torch.arange(n, dtype=torch.int32, device=device)
    cell_max = torch.where(cell_start[1:] > cell_start[:-1], float("inf"), float("-inf"))
    return _Cells(
        lo.tolist(),
        cell,
        dims,
        perm.int(),
        position,
        sorted_points,
        cell_start,
        box_lo,
        box_hi,
        cell_max.float(),
    )


@triton.jit
def _grid_kernel(
    points_ptr,
    order_ptr,
    position_ptr,
    start_ptr,
    cell_start_ptr,
    box_lo_ptr,
    box_hi_ptr,
    cell_max_ptr,
    cell_arg_ptr,
    min_dist_ptr,
    out_ptr,
    updates_ptr,
    ox,
    oy,
    oz,
    cell,
    nx,
    ny,
    nz,
    num_samples,
    TILE: tl.constexpr,
    SCAN: tl.constexpr,
):
    """
    Sample one cloud, touching only the cells each new sample can change.

    Parameters
    ----------
    points_ptr : pointer
        ``cells.sorted_points``.
    order_ptr, position_ptr, cell_start_ptr, box_lo_ptr, box_hi_ptr : pointer
        The matching `_Cells` fields.
    start_ptr : pointer
        One int32: original index of the first sample.
    cell_max_ptr : pointer
        ``cells.cell_max``; updated.
    cell_arg_ptr : pointer
        ``(num_cells,)`` int32 scratch: original index of each cell's
        farthest point.
    min_dist_ptr : pointer
        ``(N,)`` float32 scratch (sorted order), filled with ``+inf``.
    out_ptr : pointer
        ``(num_samples,)`` int32 output: original indices.
    updates_ptr : pointer
        One int64: how many point distances were recomputed.
    ox, oy, oz : float
        Grid origin.
    cell : float
        Cell side.
    nx, ny, nz : int
        Cells per axis.
    num_samples : int
        Samples to take.
    TILE : int
        Points per tile inside a cell.
    SCAN : int
        Cells per tile of the scan over cell maxima.
    """
    offsets = tl.arange(0, TILE)
    scan_offsets = tl.arange(0, SCAN)
    num_cells = nx * ny * nz
    first_idx = tl.load(start_ptr)
    current = tl.load(position_ptr + first_idx)
    tl.store(out_ptr, first_idx)
    updates = tl.zeros((1,), dtype=tl.int64)  # a tile: a plain 0 would be int32
    for s in range(1, num_samples):
        qx, qy, qz = load_xyz(points_ptr, current)
        # Nothing farther from the sample than its own distance can change.
        # The radius is read from memory here, not carried from the scan
        # below: Triton 3.7 mis-compiles that loop-carried float and the
        # walk then covers the whole grid (same result, far slower).
        radius2 = tl.load(min_dist_ptr + current)
        reach = tl.minimum(tl.sqrt(radius2) / cell, 1e6).to(tl.int32) + 1
        cx = cell_coord(qx, ox, cell)
        cy = cell_coord(qy, oy, cell)
        cz = cell_coord(qz, oz, cell)
        for ix in range(tl.maximum(cx - reach, 0), tl.minimum(cx + reach, nx - 1) + 1):
            for iy in range(tl.maximum(cy - reach, 0), tl.minimum(cy + reach, ny - 1) + 1):
                for iz in range(tl.maximum(cz - reach, 0), tl.minimum(cz + reach, nz - 1) + 1):
                    c = (ix * ny + iy) * nz + iz
                    first, last = cell_points(cell_start_ptr, ix, iy, iz, ny, nz)
                    if last > first:
                        # Squared distance from the sample to the cell's box:
                        # no point of the cell is nearer.
                        lx, ly, lz = load_xyz(box_lo_ptr, c)
                        hx, hy, hz = load_xyz(box_hi_ptr, c)
                        gx = tl.maximum(tl.maximum(lx - qx, qx - hx), 0.0)
                        gy = tl.maximum(tl.maximum(ly - qy, qy - hy), 0.0)
                        gz = tl.maximum(tl.maximum(lz - qz, qz - hz), 0.0)
                        if gx * gx + gy * gy + gz * gz < tl.load(cell_max_ptr + c):
                            best = -1.0
                            best_pos = 0
                            for start in range(first, last, TILE):
                                idx = start + offsets
                                largest, pos = _update_tile(
                                    points_ptr, min_dist_ptr, idx, idx < last, qx, qy, qz
                                )
                                if largest > best:  # strict: the earlier tile wins a tie
                                    best = largest
                                    best_pos = pos
                            tl.store(cell_max_ptr + c, best)
                            tl.store(cell_arg_ptr + c, tl.load(order_ptr + best_pos))
                            updates += last - first
        # The next sample: the largest cell maximum, ties to the lowest
        # original index.
        best = -1.0
        best_idx = _NO_INDEX
        for start in range(0, num_cells, SCAN):
            idx = start + scan_offsets
            mask = idx < num_cells
            values = tl.load(cell_max_ptr + idx, mask=mask, other=-1.0)
            largest = tl.max(values, 0)
            if largest >= best:
                args = tl.load(cell_arg_ptr + idx, mask=mask, other=_NO_INDEX)
                arg = tl.min(tl.where(values == largest, args, _NO_INDEX), 0)
                if largest > best:
                    best = largest
                    best_idx = arg
                else:
                    best_idx = tl.minimum(best_idx, arg)
        current = tl.load(position_ptr + best_idx)
        tl.store(out_ptr + s, best_idx)
    tl.store(updates_ptr + tl.arange(0, 1), updates)


def grid(
    points: torch.Tensor, num_samples: int, start: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """
    Sample one 3-D cloud with the grid kernel.

    Parameters
    ----------
    points : torch.Tensor
        Contiguous ``(N, 3)`` float32 on CUDA, ``N >= 1``.
    num_samples : int
        Samples to take, ``1 <= num_samples <= N``.
    start : torch.Tensor or None, optional
        Single-element int32 or int64 CUDA tensor giving the first sample;
        None starts at 0.

    Returns
    -------
    tuple of torch.Tensor or None
        ``(indices, updates)``: ``(num_samples,)`` int32 indices, and one
        int64 counting the point distances recomputed (the brute kernel does
        ``N * (num_samples - 1)``). None when a coordinate is NaN or inf.
    """
    cells = _build_cells(points)
    if cells is None:
        return None
    device = points.device
    start_i32 = (
        torch.zeros(1, dtype=torch.int32, device=device)
        if start is None
        else start.reshape(1).to(torch.int32)
    )
    min_dist = torch.full((points.shape[0],), float("inf"), device=device)
    cell_arg = torch.zeros(cells.cell_max.shape[0], dtype=torch.int32, device=device)
    out = torch.empty(num_samples, dtype=torch.int32, device=device)
    updates = torch.zeros(1, dtype=torch.int64, device=device)
    _grid_kernel[(1,)](
        cells.sorted_points,
        cells.order,
        cells.position,
        start_i32,
        cells.cell_start,
        cells.box_lo,
        cells.box_hi,
        cells.cell_max,
        cell_arg,
        min_dist,
        out,
        updates,
        *cells.origin,
        cells.cell,
        *cells.dims,
        num_samples,
        TILE=_CELL_TILE,
        SCAN=_SCAN_TILE,
        num_warps=_WARPS,
        enable_fp_fusion=False,  # as in `brute`
    )
    return out, updates
