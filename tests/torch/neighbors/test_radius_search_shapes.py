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

"""CUDA radius_search across shapes, radii, K, batches and edge cases.

Every result is checked against a float64 exhaustive reference or the CPU path.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from physicsnemo_ops.torch import radius_search
from support.radius_ref import assert_matches_reference

pytestmark = [pytest.mark.gpu, pytest.mark.torch]


def _cloud(n: int, *, batch: int | None = None, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    shape = (n, 3) if batch is None else (batch, n, 3)
    return torch.rand(shape, generator=generator).cuda()


def _assert_valid_hits(
    points: torch.Tensor,
    queries: torch.Tensor,
    radius: float,
    indices: torch.Tensor,
    counts: torch.Tensor,
) -> None:
    """Vectorised sanity check for saturated rows: unique, in-range, inside the ball, zero pads."""
    if points.ndim == 2:
        points, queries, indices, counts = points[None], queries[None], indices[None], counts[None]
    points, queries = points.cpu().double(), queries.cpu().double()
    indices, counts = indices.cpu(), counts.cpu()
    batch, num_queries, k = indices.shape
    valid = torch.arange(k)[None, None, :] < counts[..., None]
    assert torch.all(indices[~valid] == 0)
    assert torch.all(indices[valid] >= 0) and torch.all(indices[valid] < points.shape[1])
    safe = torch.where(valid, indices, torch.zeros_like(indices)).long()
    gathered = torch.gather(
        points, 1, safe.reshape(batch, num_queries * k, 1).expand(-1, -1, 3)
    ).reshape(batch, num_queries, k, 3)
    d2 = ((gathered - queries[:, :, None, :]) ** 2).sum(-1)
    # float64 check of float32 results: allow rounding slack at the boundary.
    assert torch.all(d2[valid] <= radius * radius * (1.0 + 1e-5) + 1e-12)
    sentinel = -(torch.arange(k) + 1)[None, None, :].expand_as(indices)
    filled = torch.where(valid, indices, sentinel).sort(-1).values
    assert torch.all(filled[..., 1:] != filled[..., :-1])


def _assert_same_neighbors(
    k: int,
    reference: tuple[torch.Tensor, torch.Tensor],
    other: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Counts equal everywhere; index sets equal on rows that did not saturate."""
    idx_a, cnt_a = (t.cpu() for t in reference)
    idx_b, cnt_b = (t.cpu() for t in other)
    assert torch.equal(cnt_a, cnt_b)
    unsaturated = cnt_a < k
    if bool(unsaturated.any()):
        assert torch.equal(idx_a[unsaturated].sort(-1).values, idx_b[unsaturated].sort(-1).values)


def _check_against_cpu(
    points: torch.Tensor,
    queries: torch.Tensor,
    radius: float,
    k: int,
    result: tuple[torch.Tensor, torch.Tensor],
) -> None:
    cpu = radius_search(points.cpu(), queries.cpu(), radius, k)
    _assert_same_neighbors(k, cpu, result)
    _assert_valid_hits(points, queries, radius, *result)


@pytest.mark.parametrize(
    ("batch", "n", "q", "radius", "k"),
    [
        (None, 1024, 1024, 0.05, 16),
        (None, 10000, 100, 0.05, 8),
        (None, 20000, 8000, 0.05, 32),
        (None, 20000, 512, 2.0, 8),
        (None, 20000, 512, 0.02, 8),
        (3, 15000, 200, 0.1, 16),
        (2, 3000, 300, 0.2, 12),
    ],
)
def test_shapes_match_reference(batch: int | None, n: int, q: int, radius: float, k: int) -> None:
    points = _cloud(n, batch=batch, seed=1)
    queries = _cloud(q, batch=batch, seed=2)
    indices, counts = radius_search(points, queries, radius, k)
    torch.cuda.synchronize()
    assert_matches_reference(points, queries, indices, counts, radius, k)


def test_offset_view_inputs_match_reference() -> None:
    """Contiguous views that do not start at the allocation base."""
    points = _cloud(20000 + 1, seed=3)[1:]
    queries = _cloud(300 + 1, seed=4)[1:]
    assert points.is_contiguous() and queries.is_contiguous()
    indices, counts = radius_search(points, queries, 0.1, 16)
    torch.cuda.synchronize()
    assert_matches_reference(points, queries, indices, counts, 0.1, 16)


@pytest.mark.parametrize("k", [1, 8, 16, 32, 33, 64, 100, 128])
@pytest.mark.parametrize(
    ("n", "q", "radius"),
    [(20000, 256, 0.1), (2000, 500, 0.15)],
    ids=["large", "small"],
)
def test_max_neighbors_set(n: int, q: int, radius: float, k: int) -> None:
    """K from 1 to 128, with both saturated and unsaturated rows."""
    points = _cloud(n, seed=5)
    queries = _cloud(q, seed=6)
    indices, counts = radius_search(points, queries, radius, k)
    torch.cuda.synchronize()
    assert_matches_reference(points, queries, indices, counts, radius, k)


@pytest.mark.parametrize(
    ("n", "q", "radius", "k"),
    [(5, 3, 0.5, 8), (20000, 4, 0.5, 20000)],
    ids=["small", "large"],
)
def test_fewer_points_than_max_neighbors(n: int, q: int, radius: float, k: int) -> None:
    points = _cloud(n, seed=7)
    queries = _cloud(q, seed=8)
    indices, counts = radius_search(points, queries, radius, k)
    torch.cuda.synchronize()
    assert torch.all(counts <= n)
    assert_matches_reference(points, queries, indices, counts, radius, k)


def test_same_tensor_large_cloud() -> None:
    points = _cloud(20000, seed=9)
    indices, counts = radius_search(points, points, 0.1, 16)
    torch.cuda.synchronize()
    assert torch.all(counts >= 1)  # every query finds itself
    assert_matches_reference(points, points, indices, counts, 0.1, 16)


@pytest.mark.parametrize("batched", [False, True])
def test_empty_points_with_many_queries(batched: bool) -> None:
    point_shape = (2, 0, 3) if batched else (0, 3)
    query_shape = (2, 100_000, 3) if batched else (100_000, 3)
    points = torch.empty(point_shape, device="cuda")
    queries = torch.rand(query_shape, device="cuda")
    indices, counts = radius_search(points, queries, 1.0, 8)
    torch.cuda.synchronize()
    assert indices.shape == (*query_shape[:-1], 8)
    assert torch.all(indices == 0) and torch.all(counts == 0)


@pytest.mark.parametrize("n", [20000, 3000], ids=["large", "small"])
def test_nan_and_inf_coordinates_never_match(n: int) -> None:
    points = _cloud(n, seed=10)
    points[0, 0] = float("nan")
    points[1, 2] = float("inf")
    points[2, 1] = float("-inf")
    queries = _cloud(64, seed=11)
    queries[0, 0] = float("nan")
    queries[1, 1] = float("inf")
    indices, counts = radius_search(points, queries, 0.2, 32)
    torch.cuda.synchronize()
    assert counts[0] == 0 and counts[1] == 0
    assert_matches_reference(points, queries, indices, counts, 0.2, 32)


@pytest.mark.parametrize("n", [20000, 3000], ids=["large", "small"])
def test_all_nan_cloud(n: int) -> None:
    """An all-NaN cloud yields no matches."""
    points = torch.full((n, 3), float("nan"), device="cuda")
    queries = _cloud(32, seed=12)
    indices, counts = radius_search(points, queries, 0.2, 8)
    torch.cuda.synchronize()
    assert torch.all(counts == 0) and torch.all(indices == 0)


@pytest.mark.parametrize("n", [20000, 100], ids=["large", "small"])
def test_boundary_pair_inclusive(n: int) -> None:
    """A point at float32(radius) along x from a query just below the origin is
    a hit; the other points and queries sit away from the pair."""
    radius = 0.3
    padding = _cloud(n - 1, seed=13) + 5.0
    points = torch.cat([torch.tensor([[np.float32(radius), 0.0, 0.0]], device="cuda"), padding])
    queries = torch.cat(
        [
            torch.tensor([[-1.401298464324817e-45, 0.0, 0.0]], device="cuda"),
            _cloud(15, seed=14) + 5.0,
        ]
    )
    indices, counts = radius_search(points, queries, radius, 4)
    torch.cuda.synchronize()
    # Distances compare in float32, so this pair is a hit. The float64 exhaustive
    # reference would call it a miss (0.3000000119**2 > 0.09), so it is not consulted
    # for this exact-boundary pair.
    assert int(counts[0]) == 1 and int(indices[0, 0]) == 0
    # The remaining queries sit inside the remaining cloud and have hits; the float64
    # reference is valid away from the boundary, so check only them.
    assert_matches_reference(points, queries[1:], indices[1:], counts[1:], radius, 4)


def test_jittered_grid_points_match_cpu() -> None:
    """Jittered regular-grid points with many pairs within rounding of the
    radius: CUDA must agree with the CPU path on each one."""
    torch.manual_seed(3)
    radius, k = 0.25, 256
    base = torch.randint(-4, 5, (20000, 3)).float() * radius
    jitter = torch.randn(20000, 3) * 1e-7
    points = base + jitter
    queries = base[:500] - jitter[:500]
    result = radius_search(points.cuda(), queries.cuda(), radius, k)
    torch.cuda.synchronize()
    _check_against_cpu(points, queries, radius, k, result)


@pytest.mark.parametrize(
    ("n", "q", "radius", "k"),
    [(30000, 1024, 0.1, 32), (4000, 400, 0.1, 16)],
    ids=["large", "small"],
)
def test_repeated_calls_agree(n: int, q: int, radius: float, k: int) -> None:
    """Counts are deterministic; index sets are deterministic on unsaturated
    rows (the subset returned for a saturated row is not pinned)."""
    points = _cloud(n, seed=15)
    queries = _cloud(q, seed=16)
    first = radius_search(points, queries, radius, k)
    for _ in range(3):
        again = radius_search(points, queries, radius, k)
        torch.cuda.synchronize()
        _assert_same_neighbors(k, first, again)


@pytest.mark.parametrize("radius", [0.01, 0.02, 0.05, 0.25, 1.0, 2.5])
@pytest.mark.parametrize(
    "n",
    [1_000, 20_000, pytest.param(300_000, marks=pytest.mark.slow)],
)
def test_cpu_cuda_parity_sweep(radius: float, n: int) -> None:
    """CUDA across the radius/size plane against the CPU path."""
    k = 32
    q = min(n, 512)
    points = _cloud(n, seed=21)
    queries = _cloud(q, seed=22)
    result = radius_search(points, queries, radius, k)
    torch.cuda.synchronize()
    _check_against_cpu(points, queries, radius, k, result)
