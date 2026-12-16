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
Native (plain torch) ``radius_search``: a brute-force implementation.

Every query tests every point. A query with at most K hits returns them in
index order. A saturated query returns K hits drawn at random without
replacement from a generator seeded once per call, so the result is
reproducible for the same inputs: ``points`` mode draws every hit with the
same probability; ``volume`` mode weights the draw so the picks spread over
the ball's volume.

Time grows as N * Q; memory is bounded by processing queries in chunks.
"""

from __future__ import annotations

import torch

# (query, point) pairs per chunk.
CHUNK_PAIRS = 1 << 24

_SAMPLE_VOLUME = 1
_SEED = 0
_CPU_GRID_MIN_POINTS = 2048
_OFF27 = torch.cartesian_prod(
    torch.tensor([-1, 0, 1]), torch.tensor([-1, 0, 1]), torch.tensor([-1, 0, 1])
)


def _search_cloud_cpu_grid(
    points: torch.Tensor,
    queries: torch.Tensor,
    radius: float,
    max_neighbors: int,
    sample_mode: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Vectorized CPU uniform-grid radius search for one cloud.

    Parameters
    ----------
    points : torch.Tensor
        ``(N, 3)`` float32 on CPU.
    queries : torch.Tensor
        ``(Q, 3)`` float32 on CPU.
    radius : float
        Positive finite radius.
    max_neighbors : int
        Output capacity K.
    sample_mode : int
        0 (points) or 1 (volume).
    generator : torch.Generator
        RNG for saturated rows.

    Returns
    -------
    indices : torch.Tensor
        ``(Q, K)`` int32; entries past ``counts`` are 0.
    counts : torch.Tensor
        ``(Q,)`` int32, ``min(hits, K)``.
    """
    from ._cpu_grid import build_point_grid, expand_cells

    q_total, k = queries.shape[0], max_neighbors
    indices = torch.zeros(q_total, k, dtype=torch.int32)
    counts = torch.zeros(q_total, dtype=torch.int32)
    grid = build_point_grid(points, cell=float(radius))
    if grid is None:
        return indices, counts

    nx, ny, nz = grid.dims
    num_cells = nx * ny * nz
    r = torch.tensor(radius, dtype=torch.float32)
    r2 = r * r
    q_chunk = 4096

    for qs in range(0, q_total, q_chunk):
        qe = min(q_total, qs + q_chunk)
        qq = queries[qs:qe]
        m = qe - qs
        q_finite = torch.isfinite(qq).all(1)
        q_safe = torch.where(q_finite[:, None], qq, grid.origin[None, :])
        q_ijk = ((q_safe - grid.origin) / grid.cell).floor().long()
        nb = q_ijk[:, None, :] + _OFF27[None, :, :]
        in_b = (
            q_finite[:, None]
            & (nb[..., 0] >= 0)
            & (nb[..., 0] < nx)
            & (nb[..., 1] >= 0)
            & (nb[..., 1] < ny)
            & (nb[..., 2] >= 0)
            & (nb[..., 2] < nz)
        )
        nb_c = nb.clamp(min=0)
        nb_cid = ((nb_c[..., 0] * ny + nb_c[..., 1]) * nz + nb_c[..., 2]).clamp(max=num_cells - 1)
        rep_q, rep_p = expand_cells(grid.cell_start, nb_cid, in_b)
        if rep_q.numel() == 0:
            continue

        pts_c = grid.sorted_points[rep_p]
        qry_c = qq[rep_q]
        dx = pts_c[:, 0] - qry_c[:, 0]
        dy = pts_c[:, 1] - qry_c[:, 1]
        dz = pts_c[:, 2] - qry_c[:, 2]
        hit = dx * dx + dy * dy + dz * dz <= r2
        if not bool(hit.any()):
            continue

        hit_q = rep_q[hit]
        hit_p = grid.order[rep_p[hit]]
        row_cnt = torch.bincount(hit_q, minlength=m)
        counts[qs:qe] = row_cnt.clamp(max=k).to(torch.int32)

        # Sort hits by (hit_q, hit_p) so unsaturated rows are already in index order.
        order_hits = torch.argsort(hit_q * points.shape[0] + hit_p)
        hit_q = hit_q[order_hits]
        hit_p = hit_p[order_hits]
        saturated = row_cnt > k

        # Unsaturated rows: scatter directly into [0..count).
        unsat_mask = ~saturated[hit_q]
        if bool(unsat_mask.any()):
            uq = hit_q[unsat_mask]
            up = hit_p[unsat_mask]
            u_cnt = torch.bincount(uq, minlength=m)
            u_starts = u_cnt.cumsum(0) - u_cnt
            u_pos = torch.arange(uq.numel()) - u_starts.repeat_interleave(u_cnt)
            indices[qs + uq, u_pos] = up.to(torch.int32)

        # Saturated rows: Efraimidis-Spirakis sampling over hits only.
        if bool(saturated.any()):
            sat_rows = torch.nonzero(saturated, as_tuple=False).squeeze(1)
            sat_mask = saturated[hit_q]
            sq = hit_q[sat_mask]
            sp = hit_p[sat_mask]
            s_dx = dx[hit][order_hits][sat_mask]
            s_dy = dy[hit][order_hits][sat_mask]
            s_dz = dz[hit][order_hits][sat_mask]
            u = torch.rand(sq.numel(), generator=generator, dtype=torch.float64)
            key = -torch.log1p(-u)
            if sample_mode == _SAMPLE_VOLUME:
                octant = (s_dx >= 0).long() * 4 + (s_dy >= 0).long() * 2 + (s_dz >= 0).long()
                per_oct = torch.zeros(m, 8, dtype=torch.float64)
                per_oct.index_put_((sq, octant), torch.ones_like(key), accumulate=True)
                key = key * per_oct[sq, octant]

            # Pack saturated rows into (num_sat, max_hits) for one vectorized topk.
            sat_remap = torch.full((m,), -1, dtype=torch.long)
            sat_remap[sat_rows] = torch.arange(sat_rows.numel())
            loc_q = sat_remap[sq]
            s_cnt = row_cnt[sat_rows]
            max_h = int(s_cnt.max())
            s_starts = s_cnt.cumsum(0) - s_cnt
            lpos = torch.arange(sq.numel()) - s_starts.repeat_interleave(s_cnt)
            pad_key = torch.full((sat_rows.numel(), max_h), torch.inf, dtype=torch.float64)
            pad_p = torch.zeros((sat_rows.numel(), max_h), dtype=torch.int32)
            pad_key[loc_q, lpos] = key
            pad_p[loc_q, lpos] = sp.to(torch.int32)
            _, top_pos = torch.topk(pad_key, k, dim=1, largest=False)
            picked = pad_p.gather(1, top_pos).sort(1).values
            indices[qs + sat_rows] = picked

    return indices, counts


def search_rows(
    points: torch.Tensor,
    queries: torch.Tensor,
    radius: float,
    max_neighbors: int,
    sample_mode: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Search some queries of one cloud.

    Parameters
    ----------
    points : torch.Tensor
        ``(N, 3)`` float32, ``N >= 1``.
    queries : torch.Tensor
        ``(q, 3)`` float32.
    radius : float
        Positive finite radius.
    max_neighbors : int
        Output capacity K.
    sample_mode : int
        0 (points) or 1 (volume).
    generator : torch.Generator
        Source of the random draws for saturated queries (on the points'
        device).

    Returns
    -------
    indices : torch.Tensor
        ``(q, K)`` int32; entries past ``counts`` are 0.
    counts : torch.Tensor
        ``(q,)`` int32, ``min(hits, K)``.
    """
    n, k, device = points.shape[0], max_neighbors, points.device
    dim = points.shape[1]
    r = torch.tensor(radius, dtype=torch.float32, device=device)
    if dim == 3:
        dx = points[None, :, 0] - queries[:, None, 0]
        dy = points[None, :, 1] - queries[:, None, 1]
        dz = points[None, :, 2] - queries[:, None, 2]
        hit = dx * dx + dy * dy + dz * dz <= r * r  # NaN never hits
    else:
        d2 = torch.cdist(
            queries, points, p=2.0, compute_mode="donot_use_mm_for_euclid_dist"
        ).square()
        hit = d2 <= r * r  # NaN never hits
    count = hit.sum(1)
    # Sort key per (query, point): index order when unsaturated, else a
    # random key (smallest K win). Volume mode weights each hit by the hit
    # count of its octant (Efraimidis-Spirakis: key = -log(u) / w).
    key = torch.arange(n, device=device, dtype=torch.float64)[None, :].expand(hit.shape)
    saturated = count > k
    if bool(saturated.any()):
        u = torch.rand(hit.shape, generator=generator, device=device, dtype=torch.float64)
        rand_key = -torch.log1p(-u)
        if sample_mode == _SAMPLE_VOLUME:
            if dim == 3:
                octant = (dx >= 0).long() * 4 + (dy >= 0).long() * 2 + (dz >= 0).long()
            else:
                octant = torch.zeros(hit.shape, dtype=torch.long, device=device)
                for axis in range(min(dim, 3)):
                    diff_a = points[None, :, axis] - queries[:, None, axis]
                    octant = octant * 2 + (diff_a >= 0).long()
            per_octant = torch.zeros(hit.shape[0], 8, device=device, dtype=torch.float64)
            per_octant.scatter_add_(1, octant, hit.double())
            rand_key = rand_key * per_octant.gather(1, octant)
        key = torch.where(saturated[:, None], rand_key, key)
    key = torch.where(hit, key, torch.inf)
    indices = torch.zeros(queries.shape[0], k, dtype=torch.int32, device=device)
    take = min(k, n)
    best, idx = torch.topk(key, take, dim=1, largest=False, sorted=True)
    if bool(saturated.any()):
        # Saturated rows: report the sample in index order.
        idx = torch.where(saturated[:, None], idx.sort(1).values, idx)
        best = torch.where(saturated[:, None], best.sort(1).values, best)
    indices[:, :take] = torch.where(best < torch.inf, idx, 0).to(torch.int32)
    return indices, count.clamp(max=k).to(torch.int32)


def radius_search(
    points: torch.Tensor,
    queries: torch.Tensor,
    radius: float,
    max_neighbors: int,
    sample_mode: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run the search on batched, contiguous inputs.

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
        0 (points) or 1 (volume).

    Returns
    -------
    indices : torch.Tensor
        ``(B, Q, K)`` int32; entries past ``counts`` are 0.
    counts : torch.Tensor
        ``(B, Q)`` int32, ``min(hits, K)``.
    """
    batch, n, num_queries = points.shape[0], points.shape[1], queries.shape[1]
    device = points.device
    indices = torch.zeros(batch, num_queries, max_neighbors, dtype=torch.int32, device=device)
    counts = torch.zeros(batch, num_queries, dtype=torch.int32, device=device)
    if batch == 0 or n == 0 or num_queries == 0:
        return indices, counts
    generator = torch.Generator(device=device).manual_seed(_SEED)
    if not points.is_cuda and n > _CPU_GRID_MIN_POINTS:
        for b in range(batch):
            indices[b], counts[b] = _search_cloud_cpu_grid(
                points[b], queries[b], radius, max_neighbors, sample_mode, generator
            )
        return indices, counts
    chunk = max(1, CHUNK_PAIRS // n)
    for b in range(batch):
        for start in range(0, num_queries, chunk):
            rows = slice(start, start + chunk)
            indices[b, rows], counts[b, rows] = search_rows(
                points[b], queries[b, rows], radius, max_neighbors, sample_mode, generator
            )
    return indices, counts
