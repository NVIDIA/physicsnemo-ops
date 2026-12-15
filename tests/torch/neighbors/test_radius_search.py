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

"""Torch correctness, compile, and transform tests for radius_search."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from physicsnemo_ops.torch import radius_search
from physicsnemo_ops.torch.radius_search import _radius_search_op
from support.radius_ref import assert_matches_reference as _assert_matches_reference

pytestmark = pytest.mark.torch


def _build_physicsnemo_problem(device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the deterministic fixture from PhysicsNeMo's radius-search tests."""
    base = torch.linspace(0, 10, 11, device=device)
    x, y, z = torch.meshgrid(base, base, base, indexing="ij")
    queries = torch.stack((x.flatten(), y.flatten(), z.flatten()), dim=1)
    displacements = torch.tensor(
        [
            [-0.05, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.0, 0.15, 0.0],
            [0.0, -0.2, 0.0],
            [0.0, 0.0, 0.25],
            [0.0, 0.0, -0.3],
        ],
        device=device,
    )
    points = (queries[None, :, :] + displacements[:, None, :]).reshape(-1, 3)
    return points, queries


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("batch_size", [None, 1, 2, 4], ids=["unbatched", "b1", "b2", "b4"])
def test_radius_search_matches_brute_force(device: str, batch_size: int | None) -> None:
    points = torch.tensor(
        [
            [0.5, 0.0, 0.0],
            [0.5001, 0.0, 0.0],
            [0.4999, 0.0, 0.0],
            [-0.5, 0.0, 0.0],
            [-0.5001, 0.0, 0.0],
            [-1.25, -1.0, -1.0],
            [-0.75, -1.0, -1.0],
            [3.0, 3.0, 3.0],
        ],
        dtype=torch.float32,
        device=device,
    )
    queries = torch.tensor(
        [[0.0, 0.0, 0.0], [-1.0, -1.0, -1.0], [8.0, 8.0, 8.0]],
        dtype=torch.float32,
        device=device,
    )
    if batch_size is not None:
        points = torch.stack([points + batch * 16.0 for batch in range(batch_size)])
        queries = torch.stack([queries + batch * 16.0 for batch in range(batch_size)])

    indices, counts = radius_search(points, queries, 0.5, 12)
    _assert_matches_reference(points, queries, indices, counts, 0.5, 12)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("max_neighbors", [1, 3, 8])
def test_radius_search_physicsnemo_fixture(device: str, max_neighbors: int) -> None:
    points, queries = _build_physicsnemo_problem(device)
    indices, counts = radius_search(points, queries, 0.17, max_neighbors)
    _assert_matches_reference(points, queries, indices, counts, 0.17, max_neighbors)
    assert torch.all(counts == min(3, max_neighbors))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("batched", [False, True])
def test_radius_search_same_tensor_and_truncation(device: str, batched: bool) -> None:
    torch.manual_seed(42)
    points = torch.rand(64, 3, device=device, dtype=torch.float32)
    if batched:
        points = torch.stack((points, points + 10.0))
    indices, counts = radius_search(points, points, 100.0, 7)
    _assert_matches_reference(points, points, indices, counts, 100.0, 7)
    assert torch.all(counts == 7)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("batched", [False, True])
def test_radius_search_empty_inputs(device: str, batched: bool) -> None:
    point_shape = (2, 0, 3) if batched else (0, 3)
    query_shape = (2, 1, 3) if batched else (1, 3)
    empty_points = torch.empty(point_shape, device=device, dtype=torch.float32)
    queries = torch.zeros(query_shape, device=device, dtype=torch.float32)
    indices, counts = radius_search(empty_points, queries, 1.0, 4)
    _assert_matches_reference(empty_points, queries, indices, counts, 1.0, 4)

    points = torch.zeros(query_shape, device=device, dtype=torch.float32)
    empty_query_shape = (2, 0, 3) if batched else (0, 3)
    empty_queries = torch.empty(empty_query_shape, device=device, dtype=torch.float32)
    indices, counts = radius_search(points, empty_queries, 1.0, 4)
    _assert_matches_reference(points, empty_queries, indices, counts, 1.0, 4)


def test_radius_search_validation() -> None:
    points = torch.zeros(4, 3)
    queries = torch.zeros(2, 3)
    with pytest.raises(ValueError, match="positive finite"):
        radius_search(points, queries, 0.0, 4)
    with pytest.raises(ValueError, match="positive"):
        radius_search(points, queries, 1.0, 0)
    with pytest.raises(TypeError, match="float32"):
        radius_search(points.double(), queries.double(), 1.0, 4)
    with pytest.raises(ValueError, match="rank 2"):
        radius_search(points.unsqueeze(0), queries, 1.0, 4)
    with pytest.raises(ValueError, match="batch sizes"):
        radius_search(points.expand(2, 4, 3), queries.expand(3, 2, 3), 1.0, 4)
    with pytest.raises(ValueError, match="coordinate dim"):
        radius_search(points[:, :2], queries, 1.0, 4)
    with pytest.raises(TypeError, match="must match"):
        radius_search(points, queries.double(), 1.0, 4)


@pytest.mark.gpu
def test_radius_search_opcheck() -> None:
    torch.manual_seed(7)
    points = torch.rand(32, 3, device="cuda")
    queries = torch.rand(12, 3, device="cuda")
    torch.library.opcheck(
        _radius_search_op,
        (points, queries, 0.3, 8, 0),
        test_utils=("test_schema", "test_faketensor", "test_aot_dispatch_dynamic"),
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_radius_search_compile_matches_eager(device: str) -> None:
    torch.manual_seed(7)
    points = torch.rand(32, 3, device=device)
    queries = torch.rand(12, 3, device=device)

    def search(p, q):
        return radius_search(p, q, 0.3, 32)

    eager = search(points, queries)
    compiled = torch.compile(search, fullgraph=True)(points, queries)
    _assert_matches_reference(points, queries, *eager, 0.3, 32)
    torch.testing.assert_close(compiled[0].sort(-1).values, eager[0].sort(-1).values)
    torch.testing.assert_close(compiled[1], eager[1])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_radius_search_vmap_matches_loop(device: str) -> None:
    torch.manual_seed(11)
    points = torch.rand(3, 24, 3, device=device)
    queries = torch.rand(3, 7, 3, device=device)
    mapped = torch.vmap(lambda p, q: radius_search(p, q, 0.4, 24))(points, queries)
    loop = tuple(
        torch.stack(values)
        for values in zip(
            *(radius_search(points[i], queries[i], 0.4, 24) for i in range(3)),
            strict=True,
        )
    )
    _assert_matches_reference(points, queries, *mapped, 0.4, 24)
    torch.testing.assert_close(mapped[0].sort(-1).values, loop[0].sort(-1).values)
    torch.testing.assert_close(mapped[1], loop[1])


@pytest.mark.gpu
def test_boundary_pair_cpu_cuda_parity():
    """A neighbor at float32(radius) along x from a query just below the origin
    is found on both CPU and CUDA."""
    pts = torch.tensor([[np.float32(0.3), 0.0, 0.0]])
    qs = torch.tensor([[-1.401298464324817e-45, 0.0, 0.0]])
    _, cnt_cpu = radius_search(pts, qs, radius=0.3, max_neighbors=4)
    _, cnt_gpu = radius_search(pts.cuda(), qs.cuda(), radius=0.3, max_neighbors=4)
    assert int(cnt_cpu[0]) == int(cnt_gpu[0].cpu()) == 1


@pytest.mark.gpu
def test_jittered_grid_points_cpu_cuda_parity():
    """CPU-vs-CUDA parity on jittered regular-grid points."""
    torch.manual_seed(3)
    radius, k = 0.25, 64
    base = torch.randint(-4, 5, (2000, 3)).float() * radius
    jitter = torch.randn(2000, 3) * 1e-7
    pts = base + jitter
    qs = base[:500] - jitter[:500]
    idx_cpu, cnt_cpu = radius_search(pts, qs, radius=radius, max_neighbors=k)
    idx_gpu, cnt_gpu = radius_search(pts.cuda(), qs.cuda(), radius=radius, max_neighbors=k)
    assert torch.equal(cnt_cpu, cnt_gpu.cpu())
    for qi in range(qs.shape[0]):
        n = int(cnt_cpu[qi])
        if n < k:
            assert set(idx_cpu[qi, :n].tolist()) == set(idx_gpu[qi, :n].cpu().tolist())


def test_float32_exact_radius_included():
    """A point at exactly float32(radius) from the query is included."""
    pts = torch.tensor([[np.float32(0.3), 0.0, 0.0]])
    qs = torch.zeros(1, 3)
    _, cnt = radius_search(pts, qs, radius=0.3, max_neighbors=4)
    assert int(cnt[0]) == 1


@pytest.mark.gpu
def test_nan_coordinates_never_match():
    """NaN points and NaN queries yield zero matches."""
    pts = torch.tensor([[0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0]])
    qs = torch.tensor([[0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0]])
    for dev in ("cpu", "cuda"):
        _, cnt = radius_search(pts.to(dev), qs.to(dev), radius=0.5, max_neighbors=4)
        assert cnt.tolist() == [1, 0]  # real query finds real point only


@pytest.mark.parametrize("dim", [1, 2, 4, 8])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_radius_search_nd_matches_cdist(dim, device):
    """D < 3 zero-pads to 3D (hitting Triton/backend); D > 3 routes to native cdist."""
    gen = torch.Generator().manual_seed(100 + dim)
    pts = torch.randn(128, dim, generator=gen, dtype=torch.float32).to(device)
    qs = torch.randn(32, dim, generator=gen, dtype=torch.float32).to(device)
    radius = 0.8 * (dim**0.5)
    k = 128

    idx, cnt = radius_search(pts, qs, radius=radius, max_neighbors=k)
    d2 = torch.cdist(qs, pts, p=2.0, compute_mode="donot_use_mm_for_euclid_dist").square()
    ref_hits = d2 <= (radius * radius)
    assert torch.equal(cnt, ref_hits.sum(dim=1).to(torch.int32))
    for qi in range(qs.shape[0]):
        n = int(cnt[qi])
        assert set(idx[qi, :n].tolist()) == set(ref_hits[qi].nonzero(as_tuple=True)[0].tolist())


def test_radius_search_mismatched_dims_rejected():
    with pytest.raises(ValueError, match="coordinate dim"):
        radius_search(torch.randn(10, 2), torch.randn(5, 3), radius=0.5, max_neighbors=4)
