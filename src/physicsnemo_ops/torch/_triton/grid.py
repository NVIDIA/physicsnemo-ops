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
A uniform grid over one point cloud, and the small Triton helpers that read it.

Building (plain torch): the bounding box of the finite points is cut into
cubic cells of side ``cell``. Points are sorted by cell, stably, so the points
of one cell keep their index order. The points of cell ``c`` are then
``sorted_points[cell_start[c] : cell_start[c + 1]]``, and ``order`` maps each
sorted position back to the original point index. Points with a NaN or inf
coordinate are left out: they are never neighbours.

Cells are numbered ``c = (ix * ny + iy) * nz + iz``.
"""

from __future__ import annotations

from dataclasses import dataclass

import triton
import triton.language as tl

import torch

# Memory guard: when the requested cell is so small that the grid would have
# more than this many cells per point, the cell is enlarged.
_MAX_CELLS_PER_POINT = 4


@dataclass
class Grid:
    """
    One cloud's uniform grid.

    Attributes
    ----------
    origin : torch.Tensor
        ``(3,)`` float32 corner of cell (0, 0, 0).
    cell : float
        Cell side.
    dims : tuple of int
        Cells per axis ``(nx, ny, nz)``.
    order : torch.Tensor
        ``(M,)`` int32 original index of each sorted point (finite points only).
    sorted_points : torch.Tensor
        ``(M, 3)`` float32 points sorted by cell, ``points[order]``.
    cell_start : torch.Tensor
        ``(nx * ny * nz + 1,)`` int32: cell ``c`` holds sorted points
        ``cell_start[c]`` up to (not including) ``cell_start[c + 1]``.
    """

    origin: torch.Tensor
    cell: float
    dims: tuple[int, int, int]
    order: torch.Tensor
    sorted_points: torch.Tensor
    cell_start: torch.Tensor


def build(points: torch.Tensor, cell: float | None = None) -> Grid:
    """
    Build the grid of one cloud.

    Parameters
    ----------
    points : torch.Tensor
        ``(N, 3)`` float32, ``N >= 1``.
    cell : float or None, optional
        Smallest allowed cell side. None picks one from the point density
        (about two points per cell over the bounding box).

    Returns
    -------
    Grid
        The grid; it has no points when no point is finite.
    """
    device = points.device
    ids = torch.nonzero(torch.isfinite(points).all(1)).squeeze(1)
    pts = points[ids]
    if pts.shape[0] == 0:
        empty = torch.zeros(2, dtype=torch.int32, device=device)
        return Grid(torch.zeros(3, device=device), 1.0, (1, 1, 1), ids.int(), pts, empty)

    lo = pts.min(0).values
    extent = (pts.max(0).values - lo).tolist()
    if cell is None:
        cell = max(max(extent) / (pts.shape[0] / 2) ** (1 / 3), 1e-30)

    def cells_per_axis(side: float) -> tuple[int, int, int]:
        """
        Count the cells along each axis for a cell side.

        Parameters
        ----------
        side : float
            Cell side.

        Returns
        -------
        tuple of int
            ``(nx, ny, nz)``.
        """
        return (int(extent[0] // side) + 1, int(extent[1] // side) + 1, int(extent[2] // side) + 1)

    dims = cells_per_axis(cell)
    while dims[0] * dims[1] * dims[2] > _MAX_CELLS_PER_POINT * pts.shape[0] + 64:
        cell *= 1.25
        dims = cells_per_axis(cell)

    # Cell coordinates of every point (the top face rounds into the last cell).
    ijk = ((pts - lo) / cell).long()
    ijk = torch.minimum(ijk, torch.tensor(dims, device=device) - 1)
    cell_id = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]

    cell_id, perm = torch.sort(cell_id, stable=True)
    num_cells = dims[0] * dims[1] * dims[2]
    cell_start = torch.searchsorted(cell_id, torch.arange(num_cells + 1, device=device))
    return Grid(lo, cell, dims, ids[perm].int(), pts[perm].contiguous(), cell_start.int())


# ------------------------------------------------------------- Triton helpers


@triton.jit
def load_xyz(ptr, i):
    """
    Load point ``i`` of a contiguous ``(N, 3)`` float32 array.

    Parameters
    ----------
    ptr : pointer
        The array.
    i : int
        Point index.

    Returns
    -------
    tuple
        ``(x, y, z)``.
    """
    return tl.load(ptr + 3 * i), tl.load(ptr + 3 * i + 1), tl.load(ptr + 3 * i + 2)


@triton.jit
def is_finite(x, y, z):
    """
    Report whether all three coordinates are finite.

    Parameters
    ----------
    x, y, z : float
        Coordinates.

    Returns
    -------
    bool
        False for any NaN or inf (NaN fails the comparison).
    """
    return (tl.abs(x) < float("inf")) & (tl.abs(y) < float("inf")) & (tl.abs(z) < float("inf"))


@triton.jit
def cell_coord(x, origin, cell):
    """
    Compute the cell coordinate of ``x`` along one axis.

    Parameters
    ----------
    x : float
        Coordinate.
    origin : float
        The grid origin on this axis.
    cell : float
        Cell side.

    Returns
    -------
    int
        Cell coordinate; may lie outside the grid.
    """
    return tl.floor(tl.clamp((x - origin) / cell, -1e6, 1e6)).to(tl.int32)


@triton.jit
def cell_points(cell_start_ptr, ix, iy, iz, ny, nz):
    """
    Look up the sorted points of cell ``(ix, iy, iz)``.

    Parameters
    ----------
    cell_start_ptr : pointer
        ``grid.cell_start``.
    ix, iy, iz : int
        Cell coordinates (inside the grid).
    ny, nz : int
        Cells along y and z.

    Returns
    -------
    tuple
        ``(first, last)``: the cell holds sorted points ``first`` up to (not
        including) ``last``.
    """
    c = (ix * ny + iy) * nz + iz
    return tl.load(cell_start_ptr + c), tl.load(cell_start_ptr + c + 1)
