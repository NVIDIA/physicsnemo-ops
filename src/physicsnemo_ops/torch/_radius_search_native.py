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
    chunk = max(1, CHUNK_PAIRS // n)
    for b in range(batch):
        for start in range(0, num_queries, chunk):
            rows = slice(start, start + chunk)
            indices[b, rows], counts[b, rows] = search_rows(
                points[b], queries[b, rows], radius, max_neighbors, sample_mode, generator
            )
    return indices, counts
