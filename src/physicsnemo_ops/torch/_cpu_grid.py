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
Pure-PyTorch vectorized spatial helpers for CPU native fallbacks.

Shared by CPU ``radius_search``, ``knn``, and ``sdf`` so large clouds and
meshes run in vectorized ``O(Q log N)`` / ``O(Q)`` tensor ops without any
external dependencies or Python loops over queries.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

_MAX_CELLS_PER_POINT = 4


@dataclass
class CpuGrid:
    """
    One 3-D point cloud sorted into a uniform grid of cubic cells.

    Attributes
    ----------
    origin : torch.Tensor
        ``(3,)`` float32 corner of cell ``(0, 0, 0)``.
    hi : torch.Tensor
        ``(3,)`` float32 upper bounding-box corner of finite points.
    cell : float
        Cell side length.
    dims : tuple of int
        Cells per axis ``(nx, ny, nz)``.
    order : torch.Tensor
        ``(M,)`` int64 original index of each sorted finite point.
    sorted_points : torch.Tensor
        ``(M, 3)`` float32 finite points sorted by cell.
    cell_start : torch.Tensor
        ``(nx * ny * nz + 1,)`` int64 CSR offsets per cell.
    """

    origin: torch.Tensor
    hi: torch.Tensor
    cell: float
    dims: tuple[int, int, int]
    order: torch.Tensor
    sorted_points: torch.Tensor
    cell_start: torch.Tensor


def build_point_grid(
    points: torch.Tensor,
    *,
    cell: float | None = None,
    target_per_cell: int | None = None,
) -> CpuGrid | None:
    """
    Sort the finite points of one ``(N, 3)`` cloud into a uniform 3-D grid.

    Parameters
    ----------
    points : torch.Tensor
        ``(N, 3)`` float32 cloud on CPU.
    cell : float or None, optional
        Minimum cell side (e.g. ``radius``). Enlarged if the grid would exceed
        ``_MAX_CELLS_PER_POINT * M + 64`` cells.
    target_per_cell : int or None, optional
        When ``cell`` is None, refine the cell side until occupied cells
        average at most ``1.5 * target_per_cell`` points (for surfaces).

    Returns
    -------
    CpuGrid or None
        The grid, or None if no point is finite.
    """
    ids = torch.nonzero(torch.isfinite(points).all(1), as_tuple=False).squeeze(1)
    pts = points[ids]
    m = pts.shape[0]
    if m == 0:
        return None

    lo = pts.min(0).values
    hi = pts.max(0).values
    extent = (hi - lo).tolist()
    max_cells = _MAX_CELLS_PER_POINT * m + 64

    def _dims(side: float) -> tuple[int, int, int]:
        """
        Compute cells per axis for ``side``.

        Parameters
        ----------
        side : float
            Cell side length.

        Returns
        -------
        tuple of int
            ``(nx, ny, nz)``.
        """
        return (
            int(extent[0] // side) + 1,
            int(extent[1] // side) + 1,
            int(extent[2] // side) + 1,
        )

    if cell is None:
        tgt = max(target_per_cell or 8, 1)
        side = max(max(extent) / max((m / tgt) ** (1.0 / 3.0), 1.0), 1e-12)
        dims = _dims(side)
        for _ in range(10):
            if dims[0] * dims[1] * dims[2] > max_cells:
                break
            ijk = ((pts - lo) / side).floor().long()
            ijk = torch.minimum(ijk, torch.tensor(dims, dtype=torch.long) - 1).clamp(min=0)
            cid = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
            if m / torch.unique(cid).numel() <= 1.5 * tgt:
                break
            next_side = side * 0.7
            next_dims = _dims(next_side)
            if next_dims[0] * next_dims[1] * next_dims[2] > max_cells:
                break
            side, dims = next_side, next_dims
    else:
        side = max(float(cell), 1e-12)
        dims = _dims(side)

    while dims[0] * dims[1] * dims[2] > max_cells:
        side *= 1.25
        dims = _dims(side)

    nx, ny, nz = dims
    num_cells = nx * ny * nz
    ijk = ((pts - lo) / side).floor().long()
    ijk = torch.minimum(ijk, torch.tensor(dims, dtype=torch.long) - 1).clamp(min=0)
    cid = (ijk[:, 0] * ny + ijk[:, 1]) * nz + ijk[:, 2]
    perm = torch.argsort(cid)
    cell_start = torch.zeros(num_cells + 1, dtype=torch.long)
    torch.cumsum(torch.bincount(cid, minlength=num_cells), 0, out=cell_start[1:])
    return CpuGrid(lo, hi, side, dims, ids[perm], pts[perm].contiguous(), cell_start)


def expand_runs(
    starts: torch.Tensor,
    ends: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Expand ``(m, s)`` contiguous point runs ``[starts, ends)`` into flat ``(local_q, sorted_p)``.

    Parameters
    ----------
    starts, ends : torch.Tensor
        ``(m, s)`` int64 run endpoints (empty runs have ``ends <= starts``).

    Returns
    -------
    rep_q : torch.Tensor
        ``(C,)`` int64 local query index in ``[0, m)`` (already sorted).
    rep_p : torch.Tensor
        ``(C,)`` int64 sorted point index.
    """
    m, s = starts.shape
    st = starts.reshape(-1)
    lens = (ends.reshape(-1) - st).clamp(min=0)
    nz = lens > 0
    if not bool(nz.any()):
        empty = torch.empty(0, dtype=torch.long)
        return empty, empty

    nz_starts = st[nz]
    nz_lens = lens[nz]
    nz_q = torch.arange(m).repeat_interleave(s)[nz]
    total = int(nz_lens.sum())
    seg_ends = nz_lens.cumsum(0)
    seg_starts = seg_ends - nz_lens
    rep_q = nz_q.repeat_interleave(nz_lens)
    rep_p = (
        torch.arange(total)
        - seg_starts.repeat_interleave(nz_lens)
        + nz_starts.repeat_interleave(nz_lens)
    )
    return rep_q, rep_p


def expand_cells(
    cell_start: torch.Tensor,
    nb_cid: torch.Tensor,
    in_bounds: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Expand ``(m, s)`` neighbor cell IDs into flat ``(local_q, sorted_p)`` pairs.

    Parameters
    ----------
    cell_start : torch.Tensor
        ``(num_cells + 1,)`` CSR offsets per cell.
    nb_cid : torch.Tensor
        ``(m, s)`` int64 cell IDs (clamped to valid range).
    in_bounds : torch.Tensor
        ``(m, s)`` bool mask of cells inside the grid.

    Returns
    -------
    rep_q : torch.Tensor
        ``(C,)`` int64 local query index in ``[0, m)``.
    rep_p : torch.Tensor
        ``(C,)`` int64 sorted point index.
    """
    starts = torch.where(in_bounds, cell_start[nb_cid], 0)
    ends = torch.where(in_bounds, cell_start[nb_cid + 1], 0)
    return expand_runs(starts, ends)


def _morton3d(coords_01: torch.Tensor) -> torch.Tensor:
    """
    Compute 30-bit Morton codes for ``(M, 3)`` coordinates in ``[0, 1]``.

    Parameters
    ----------
    coords_01 : torch.Tensor
        ``(M, 3)`` coordinates normalized to ``[0, 1]``.

    Returns
    -------
    torch.Tensor
        ``(M,)`` int32 Morton codes.
    """
    c = (coords_01.clamp(0.0, 1.0) * 1023.0).to(torch.int32)

    def _expand(v: torch.Tensor) -> torch.Tensor:
        """
        Spread 10 bits of ``v`` across 30 bits (every 3rd bit).

        Parameters
        ----------
        v : torch.Tensor
            10-bit integer coordinates.

        Returns
        -------
        torch.Tensor
            Bit-interleaved int32 tensor.
        """
        v = (v | (v << 16)) & 0x030000FF
        v = (v | (v << 8)) & 0x0300F00F
        v = (v | (v << 4)) & 0x030C30C3
        v = (v | (v << 2)) & 0x09249249
        return v

    return (_expand(c[:, 0]) << 2) | (_expand(c[:, 1]) << 1) | _expand(c[:, 2])


@dataclass
class CpuLbvh:
    """
    Complete-binary-tree implicit LBVH over Morton-sorted primitives.

    Attributes
    ----------
    order : torch.Tensor
        ``(M,)`` int64 original primitive index per sorted position.
    tree_lo, tree_hi : torch.Tensor
        ``(2 * pow2, 3)`` AABB corners for every internal and leaf node
        (1-indexed: root is 1, leaves are ``pow2 .. 2 * pow2 - 1``).
    pow2 : int
        Number of leaf nodes (a power of two).
    depth : int
        Tree depth (``log2(pow2)``).
    leaf_size : int
        Primitives per leaf.
    """

    order: torch.Tensor
    tree_lo: torch.Tensor
    tree_hi: torch.Tensor
    pow2: int
    depth: int
    leaf_size: int


def build_lbvh(
    prim_lo: torch.Tensor,
    prim_hi: torch.Tensor,
    centroids: torch.Tensor,
    leaf_size: int = 32,
) -> CpuLbvh:
    """
    Build an implicit complete-binary-tree LBVH over Morton-sorted primitives.

    Parameters
    ----------
    prim_lo, prim_hi : torch.Tensor
        ``(M, 3)`` per-primitive AABB corners.
    centroids : torch.Tensor
        ``(M, 3)`` per-primitive centroids used for Morton sorting.
    leaf_size : int, optional
        Number of primitives per leaf.

    Returns
    -------
    CpuLbvh
        The implicit BVH.
    """
    n = centroids.shape[0]
    dtype = prim_lo.dtype
    c_finite = torch.where(torch.isfinite(centroids), centroids, 0.0)
    lo = c_finite.min(0).values
    span = (c_finite.max(0).values - lo).clamp_min(1e-12)
    codes = _morton3d(((c_finite - lo) / span).float())
    order = torch.argsort(codes, stable=True)

    num_leaves = max(1, (n + leaf_size - 1) // leaf_size)
    pow2 = 1 << (num_leaves - 1).bit_length()
    depth = pow2.bit_length() - 1
    pad_n = pow2 * leaf_size

    ord_lo = prim_lo[order]
    ord_hi = prim_hi[order]
    if pad_n > n:
        ord_lo = torch.cat([ord_lo, torch.full((pad_n - n, 3), float("inf"), dtype=dtype)])
        ord_hi = torch.cat([ord_hi, torch.full((pad_n - n, 3), float("-inf"), dtype=dtype)])

    tree_lo = torch.empty((2 * pow2, 3), dtype=dtype)
    tree_hi = torch.empty((2 * pow2, 3), dtype=dtype)
    tree_lo[pow2:] = ord_lo.view(pow2, leaf_size, 3).amin(dim=1)
    tree_hi[pow2:] = ord_hi.view(pow2, leaf_size, 3).amax(dim=1)
    for level in range(depth - 1, -1, -1):
        s, e = 1 << level, 1 << (level + 1)
        tree_lo[s:e] = torch.minimum(tree_lo[2 * s : 2 * e : 2], tree_lo[2 * s + 1 : 2 * e : 2])
        tree_hi[s:e] = torch.maximum(tree_hi[2 * s : 2 * e : 2], tree_hi[2 * s + 1 : 2 * e : 2])
    return CpuLbvh(order, tree_lo, tree_hi, pow2, depth, leaf_size)


def box_d2(q: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """
    Compute squared Euclidean distance from points ``q`` to AABBs ``[lo, hi]``.

    Parameters
    ----------
    q, lo, hi : torch.Tensor
        Broadcastable ``(..., 3)`` tensors.

    Returns
    -------
    torch.Tensor
        ``(...,)`` squared distances (0 inside the box).
    """
    d = torch.maximum(lo - q, q - hi)
    d.clamp_(min=0.0)
    d.square_()
    return d.sum(dim=-1)
