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

"""Sampling contract of radius_search when more than K points qualify.

When K binds, the K returned indices must be a pseudo-random sample of the
qualifying points rather than a spatially one-sided subset. These tests pin
the statistics a uniform sample of a ball must have and the
exactness/uniqueness/padding guarantees that hold alongside it.
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]


def _uniform_ball_case(device: str, num_points: int, num_queries: int, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    points = torch.rand(num_points, 3, generator=gen).to(device)
    queries = (0.2 + 0.6 * torch.rand(num_queries, 3, generator=gen)).to(device)
    return points, queries


def _returned_geometry(points, queries, indices, counts, radius, max_neighbors):
    """Per saturated query: mean returned distance / r and centroid offset / r."""
    sat = counts == max_neighbors
    idx = indices[sat].long()
    q = queries[sat]
    nb = points[idx]  # (S, K, 3)
    d = (nb - q[:, None, :]).norm(dim=-1)
    offset = (nb - q[:, None, :]).mean(dim=1).norm(dim=-1)
    return (d / radius).mean(dim=1), offset / radius, int(sat.sum())


def _assert_valid(points, queries, indices, counts, radius, max_neighbors):
    """Counts saturate at K, returned indices are unique true hits, padding is zero."""
    r2 = torch.tensor(radius, dtype=torch.float32).item() ** 2
    for qi in range(queries.shape[0]):
        d2 = ((points - queries[qi]) ** 2).sum(-1)
        true_hits = int((d2 <= r2).sum())
        count = int(counts[qi])
        assert count == min(true_hits, max_neighbors)
        got = indices[qi, :count].tolist()
        assert len(got) == len(set(got))
        assert bool((d2[indices[qi, :count].long()] <= r2).all())
        assert bool((indices[qi, count:] == 0).all())


def _gaussian_ball_case(
    device: str, num_points: int, num_queries: int, sigma: float, seed: int = 7
):
    """Gaussian cluster whose density changes strongly within one radius (r = 2 sigma)."""
    gen = torch.Generator().manual_seed(seed)
    points = (sigma * torch.randn(num_points, 3, generator=gen)).to(device)
    queries = (0.5 * sigma * torch.randn(num_queries, 3, generator=gen)).to(device)
    return points, queries


# --- Planar (z = 0) cases.


def _planar(xy: torch.Tensor) -> torch.Tensor:
    return torch.cat([xy, torch.zeros(xy.shape[0], 1)], dim=1)


def _planar_disk_case(device: str, num_points: int, num_queries: int, seed: int = 21):
    gen = torch.Generator().manual_seed(seed)
    points = _planar(torch.rand(num_points, 2, generator=gen)).to(device)
    queries = _planar(0.2 + 0.6 * torch.rand(num_queries, 2, generator=gen)).to(device)
    return points, queries


def _planar_gaussian_case(
    device: str, num_points: int, num_queries: int, sigma: float, seed: int = 22
):
    gen = torch.Generator().manual_seed(seed)
    points = _planar(0.5 + sigma * torch.randn(num_points, 2, generator=gen)).to(device)
    queries = _planar(0.5 + 0.5 * sigma * torch.randn(num_queries, 2, generator=gen)).to(device)
    return points, queries


# ---------------------------------------------------------------------------
# The CUDA sampling contract on small, mid and large problems. Each case
# saturates every query.
# ---------------------------------------------------------------------------

_CUDA_CASES = {
    # size: (num_points, num_queries, radius); queries stay in [0.2, 0.8]^3 so
    # the ball lies inside the cloud and the uniform-ball statistics apply.
    "small": (20_000, 100, 0.15),  # ~230 points per ball
    "mid": (20_000, 512, 0.15),  # ~230 points per ball, more queries
    "large": (200_000, 512, 0.1),  # ~840 points per ball
}


def _cuda_case(size: str, seed: int = 0):
    num_points, num_queries, radius = _CUDA_CASES[size]
    points, queries = _uniform_ball_case("cuda", num_points, num_queries, seed=seed)
    return points, queries, radius


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("max_neighbors", [8, 32])
def test_saturated_sample_is_spatially_unbiased(device: str, max_neighbors: int) -> None:
    """A uniform sample of a ball has mean distance 0.75 r and a near-zero centroid offset.

    The centroid tolerance is 2.5x the expected norm of the mean of K
    uniform ball samples, sqrt(3 / (5 K)) r.
    """
    from physicsnemo_ops.torch import radius_search

    num_points = 60_000 if device == "cpu" else 200_000
    num_queries = 96 if device == "cpu" else 512
    radius = 0.1
    points, queries = _uniform_ball_case(device, num_points, num_queries)
    indices, counts = radius_search(points, queries, radius, max_neighbors)
    mean_d, offset, num_sat = _returned_geometry(
        points, queries, indices, counts, radius, max_neighbors
    )
    assert num_sat == num_queries  # every query saturates at this density
    assert abs(mean_d.mean().item() - 0.75) < 0.05, mean_d.mean().item()
    expected_offset = math.sqrt(3.0 / (5.0 * max_neighbors))
    assert offset.mean().item() < 2.5 * expected_offset, (offset.mean().item(), expected_offset)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("max_neighbors", [1, 5, 8, 33])
def test_saturated_results_remain_exact_unique_and_padded(device: str, max_neighbors: int) -> None:
    """Saturated rows keep the count/uniqueness/hit/padding guarantees."""
    from physicsnemo_ops.torch import radius_search

    points, queries = _uniform_ball_case(device, 20_000, 64, seed=1)
    radius = 0.12
    indices, counts = radius_search(points, queries, radius, max_neighbors)
    _assert_valid(points, queries, indices, counts, radius, max_neighbors)


@pytest.mark.parametrize("device", DEVICES)
def test_clustered_points_sample_all_sides(device: str) -> None:
    """Dense cluster where every query saturates: the sample must surround the query.

    Queries sit inside a cluster of ~16k neighbours. Check per-axis: the
    returned points must fall on both sides of the query along every axis
    for most queries.
    """
    from physicsnemo_ops.torch import radius_search

    gen = torch.Generator().manual_seed(3)
    num_points = 40_000 if device == "cpu" else 200_000
    points = (1e-3 * torch.randn(num_points, 3, generator=gen)).to(device)
    queries = (1e-3 * torch.randn(64, 3, generator=gen)).to(device)
    max_neighbors = 32
    indices, counts = radius_search(points, queries, 1e-3, max_neighbors)
    assert bool((counts == max_neighbors).all())
    nb = points[indices.long()] - queries[:, None, :]
    both_sides = ((nb > 0).any(dim=1) & (nb < 0).any(dim=1)).all(dim=1)
    assert both_sides.float().mean().item() > 0.9


@pytest.mark.parametrize("sample", ["points", "volume"])
def test_cpu_sample_is_deterministic(sample: str) -> None:
    """The CPU sample is bitwise reproducible in both modes."""
    from physicsnemo_ops.torch import radius_search

    points, queries = _uniform_ball_case("cpu", 20_000, 32, seed=2)
    a = radius_search(points, queries, 0.15, 16, sample=sample)
    b = radius_search(points, queries, 0.15, 16, sample=sample)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


@pytest.mark.parametrize("device", DEVICES)
def test_saturated_sample_follows_radial_distribution(device: str) -> None:
    """Returned distances follow the ball's own distance distribution, F(x) = x^3 for uniform density.

    Kolmogorov-Smirnov distance between the empirical CDF of returned d/r and
    x^3 must be small.
    """
    from physicsnemo_ops.torch import radius_search

    num_points = 60_000 if device == "cpu" else 200_000
    points, queries = _uniform_ball_case(
        device, num_points, 128 if device == "cpu" else 512, seed=4
    )
    radius, max_neighbors = 0.1, 32
    indices, counts = radius_search(points, queries, radius, max_neighbors)
    assert bool((counts == max_neighbors).all())
    d = (
        ((points[indices.long()] - queries[:, None, :]).norm(dim=-1) / radius)
        .flatten()
        .sort()
        .values
    )
    empirical = torch.arange(1, d.numel() + 1, device=d.device, dtype=torch.float32) / d.numel()
    ks = (empirical - d**3).abs().max().item()
    assert ks < 0.05, ks


@pytest.mark.parametrize("device", DEVICES)
def test_batched_saturated_sample_is_per_batch_and_unbiased(device: str) -> None:
    """Batched inputs: each batch samples from its own points, and the spread statistic holds per batch."""
    from physicsnemo_ops.torch import radius_search

    gen = torch.Generator().manual_seed(5)
    num_points = 40_000 if device == "cpu" else 150_000
    points = torch.rand(2, num_points, 3, generator=gen).to(device)
    queries = (0.2 + 0.6 * torch.rand(2, 96, 3, generator=gen)).to(device)
    radius, max_neighbors = 0.1, 16
    indices, counts = radius_search(points, queries, radius, max_neighbors)
    assert bool((counts == max_neighbors).all())
    for batch in range(2):
        nb = points[batch][indices[batch].long()] - queries[batch][:, None, :]
        assert bool(
            (nb.norm(dim=-1) <= radius * (1 + 1e-6)).all()
        )  # drawn from this batch's points
        assert abs((nb.norm(dim=-1) / radius).mean().item() - 0.75) < 0.06


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("max_neighbors", [8, 32, 100])
def test_volume_mode_keeps_the_contract(device: str, max_neighbors: int) -> None:
    """Volume mode: counts, uniqueness, hit membership and padding are unchanged."""
    from physicsnemo_ops.torch import radius_search

    points, queries = _uniform_ball_case(device, 20_000, 48, seed=8)
    radius = 0.12
    indices, counts = radius_search(points, queries, radius, max_neighbors, sample="volume")
    _assert_valid(points, queries, indices, counts, radius, max_neighbors)
    # a sparse case must still return every hit
    sparse = radius_search(points, queries, 0.03, 64, sample="volume")
    _assert_valid(points, queries, *sparse, 0.03, 64)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("max_neighbors", [32, 128])
def test_volume_mode_is_uniform_in_volume_when_density_is_not(
    device: str, max_neighbors: int
) -> None:
    """On a Gaussian cluster with r = 2 sigma, "points" follows the density and "volume" does not.

    A volume-uniform sample of a ball has mean distance 0.75 r and, for a
    query near the cluster centre, a near-zero centroid. A density-following
    sample of the same ball has more points near the centre (mean distance
    well below 0.75 r) and a centroid pulled toward the cluster centre;
    "volume" removes most of that pull.
    """
    from physicsnemo_ops.torch import radius_search

    num_points = 60_000 if device == "cpu" else 200_000
    sigma = 0.025
    points, queries = _gaussian_ball_case(
        device, num_points, 128 if device == "cpu" else 512, sigma
    )
    radius = 2 * sigma  # density falls to ~13% from the query to the rim
    stats = {}
    for mode in ("points", "volume"):
        indices, counts = radius_search(points, queries, radius, max_neighbors, sample=mode)
        assert bool((counts == max_neighbors).all())
        mean_d, offset, _ = _returned_geometry(
            points, queries, indices, counts, radius, max_neighbors
        )
        stats[mode] = (mean_d.mean().item(), offset.mean().item())
    assert stats["points"][0] < 0.70, stats  # density-following sample sits closer to the query
    assert stats["volume"][1] < 0.6 * stats["points"][1], stats  # centroid pull removed


@pytest.mark.parametrize("device", DEVICES)
def test_volume_mode_covers_the_whole_ball(device: str) -> None:
    """With a large K, picks land in most of a 4x4x4 partition of the ball's bounding cube."""
    from physicsnemo_ops.torch import radius_search

    points, queries = _uniform_ball_case(device, 60_000 if device == "cpu" else 200_000, 64, seed=9)
    radius, max_neighbors = 0.15, 128
    indices, counts = radius_search(points, queries, radius, max_neighbors, sample="volume")
    assert bool((counts == max_neighbors).all())
    nb = (points[indices.long()] - queries[:, None, :]) / radius  # (Q, K, 3) in [-1, 1]
    voxel = ((nb + 1) * 2).floor().clamp(0, 3).long()
    flat = (voxel[..., 0] * 4 + voxel[..., 1]) * 4 + voxel[..., 2]
    occupied_per_query = torch.stack([torch.bincount(f, minlength=64) > 0 for f in flat]).sum(1)
    # 56 voxels intersect the ball meaningfully (the 8 corners hold 1.5% volume each and
    # rarely draw a pick); expect most of the 48 non-corner voxels
    assert occupied_per_query.float().mean().item() > 44, occupied_per_query.float().mean().item()


def test_sample_argument_is_validated() -> None:
    """Unknown sample modes are rejected."""
    from physicsnemo_ops.torch import radius_search

    points = torch.rand(100, 3)
    with pytest.raises(ValueError, match="sample must be one of"):
        radius_search(points, points, 0.1, 4, sample="closest")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("sample", ["points", "volume"])
def test_planar_disk_sample_is_uniform_in_area(device: str, sample: str) -> None:
    """Uniform planar points: both modes must return a uniform-in-area sample of the disk.

    Uniform in area means mean distance 2/3 r and a centroid at the query;
    the expected centroid norm of K uniform disk samples is sqrt(1 / (2 K)) r.
    """
    from physicsnemo_ops.torch import radius_search

    num_points = 60_000 if device == "cpu" else 200_000
    num_queries = 128 if device == "cpu" else 1024
    points, queries = _planar_disk_case(device, num_points, num_queries)
    radius, max_neighbors = 0.05 if device == "cuda" else 0.09, 32
    indices, counts = radius_search(points, queries, radius, max_neighbors, sample=sample)
    assert bool((counts == max_neighbors).all())
    mean_d, offset, _ = _returned_geometry(points, queries, indices, counts, radius, max_neighbors)
    assert abs(mean_d.mean().item() - 2.0 / 3.0) < 0.04, mean_d.mean().item()
    assert offset.mean().item() < 2.5 * math.sqrt(1.0 / (2.0 * max_neighbors)), offset.mean().item()


@pytest.mark.parametrize("device", DEVICES)
def test_planar_gaussian_volume_mode_removes_density_pull(device: str) -> None:
    """Planar Gaussian cluster, r = 2 sigma: "points" centroids are pulled to the cluster, "volume" ones are not."""
    from physicsnemo_ops.torch import radius_search

    num_points = 60_000 if device == "cpu" else 200_000
    sigma = 0.01
    points, queries = _planar_gaussian_case(
        device, num_points, 128 if device == "cpu" else 1024, sigma
    )
    radius, max_neighbors = 2 * sigma, 32
    offsets = {}
    for sample in ("points", "volume"):
        indices, counts = radius_search(points, queries, radius, max_neighbors, sample=sample)
        assert bool((counts == max_neighbors).all())
        _, offset, _ = _returned_geometry(points, queries, indices, counts, radius, max_neighbors)
        offsets[sample] = offset.mean().item()
    assert offsets["points"] > 0.15, offsets  # the density pull is real on this input
    assert offsets["volume"] < 0.6 * offsets["points"], offsets
    assert offsets["volume"] < 0.13, (
        offsets
    )  # close to the sqrt(1/(2K)) = 0.125 r of a balanced sample


@pytest.mark.gpu
@pytest.mark.parametrize("size", ["small", "mid", "large"])
@pytest.mark.parametrize("max_neighbors", [8, 32])
def test_cuda_sample_is_spatially_unbiased(size: str, max_neighbors: int) -> None:
    """Mean returned distance 0.75 r and a near-zero centroid on CUDA."""
    from physicsnemo_ops.torch import radius_search

    points, queries, radius = _cuda_case(size)
    indices, counts = radius_search(points, queries, radius, max_neighbors)
    mean_d, offset, num_sat = _returned_geometry(
        points, queries, indices, counts, radius, max_neighbors
    )
    assert num_sat == queries.shape[0]
    assert abs(mean_d.mean().item() - 0.75) < 0.05, (size, mean_d.mean().item())
    expected_offset = math.sqrt(3.0 / (5.0 * max_neighbors))
    assert offset.mean().item() < 2.5 * expected_offset, (size, offset.mean().item())


@pytest.mark.gpu
@pytest.mark.parametrize("size", ["small", "mid", "large"])
def test_cuda_sample_follows_radial_distribution(size: str) -> None:
    """KS distance of the returned d/r to x^3 stays small on CUDA."""
    from physicsnemo_ops.torch import radius_search

    points, queries, radius = _cuda_case(size, seed=4)
    max_neighbors = 32
    indices, counts = radius_search(points, queries, radius, max_neighbors)
    assert bool((counts == max_neighbors).all())
    d = (
        ((points[indices.long()] - queries[:, None, :]).norm(dim=-1) / radius)
        .flatten()
        .sort()
        .values
    )
    empirical = torch.arange(1, d.numel() + 1, device=d.device, dtype=torch.float32) / d.numel()
    ks = (empirical - d**3).abs().max().item()
    assert ks < 0.05, (size, ks)


@pytest.mark.gpu
@pytest.mark.parametrize("size", ["small", "mid", "large"])
@pytest.mark.parametrize("sample", ["points", "volume"])
@pytest.mark.parametrize("max_neighbors", [1, 5, 33, 128])
def test_cuda_sample_keeps_the_contract(size: str, sample: str, max_neighbors: int) -> None:
    """Counts, uniqueness, hit membership and zero padding survive sampling on CUDA."""
    from physicsnemo_ops.torch import radius_search

    points, queries, radius = _cuda_case(size, seed=1)
    # Search every query, check the first 48.
    indices, counts = radius_search(points, queries, radius, max_neighbors, sample=sample)
    m = 48
    _assert_valid(points, queries[:m], indices[:m], counts[:m], radius, max_neighbors)


@pytest.mark.gpu
@pytest.mark.parametrize("size", ["small", "mid", "large"])
def test_cuda_unsaturated_rows_are_the_exact_hit_set(size: str) -> None:
    """Rows with fewer than K hits are the exact hit set in every sample mode."""
    from physicsnemo_ops.torch import radius_search
    from support.radius_ref import assert_matches_reference

    points, queries, radius = _cuda_case(size, seed=2)
    max_neighbors = 4096  # far above any ball's population: nothing saturates
    # Search every query, check the first 64.
    indices, counts = radius_search(points, queries, radius, max_neighbors, sample="volume")
    assert bool((counts < max_neighbors).all())
    m = 64
    assert_matches_reference(points, queries[:m], indices[:m], counts[:m], radius, max_neighbors)
