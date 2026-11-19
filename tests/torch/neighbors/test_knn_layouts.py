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

"""Exactness tests for the CUDA knn against a float64 reference.

Covers small to large clouds and query sets, uniform / surface / two-scale /
lattice layouts, grid queries around a shell, a range of k, N < k padding, batches
(including many tiny clouds), and non-finite points. Exact ties are checked
bit for bit on a dyadic lattice.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from physicsnemo_ops.torch import knn

pytestmark = [pytest.mark.gpu, pytest.mark.torch]


def _car_shell(rng: np.random.Generator, n: int) -> np.ndarray:
    v = rng.standard_normal((n, 3)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
    half = np.array([2.0, 0.8, 0.6], dtype=np.float32)
    r = np.sum(np.abs(v / half) ** 4, axis=1, keepdims=True) ** -0.25
    return (v * r + rng.standard_normal((n, 3)).astype(np.float32) * 0.004).astype(np.float32)


def _grid(n: int) -> np.ndarray:
    """Regular grid over a box 4x the shell."""
    side = int(np.ceil(n ** (1.0 / 3.0)))
    ax = np.linspace(-8.0, 8.0, side, dtype=np.float32)
    g = np.stack(np.meshgrid(ax, ax * 0.4, ax * 0.3, indexing="ij"), -1).reshape(-1, 3)
    return np.ascontiguousarray(g[:n])


def _clustered(rng: np.random.Generator, n: int) -> np.ndarray:
    """Two scales, 1e3 apart."""
    a = n // 2
    return np.concatenate(
        [rng.standard_normal((a, 3)) * 0.01, rng.standard_normal((n - a, 3)) * 10.0]
    ).astype(np.float32)


def _lattice(rng: np.random.Generator, n: int) -> np.ndarray:
    """Random subset of an integer lattice at pitch 2^-6: exact fp32 ties everywhere."""
    m = int(np.ceil(n ** (1.0 / 3.0)))
    idx = rng.permutation(m**3)[:n]
    ijk = np.stack([idx // (m * m), (idx // m) % m, idx % m], -1).astype(np.float32)
    return ((ijk - m // 2) * (1.0 / 64.0)).astype(np.float32)


LAYOUTS: dict[str, Callable[[np.random.Generator, int], np.ndarray]] = {
    "uniform": lambda rng, n: rng.random((n, 3), dtype=np.float32),
    "surface": _car_shell,
    "clustered": _clustered,
    "lattice": _lattice,
}


def _case(layout: str, n: int, q: int, *, seed: int = 0, subset: bool = False):
    rng = np.random.default_rng(seed)
    pts = LAYOUTS[layout](rng, n)
    qry = pts[rng.permutation(n)[:q]] if subset else LAYOUTS[layout](rng, q)
    return torch.from_numpy(np.ascontiguousarray(pts)).cuda(), torch.from_numpy(
        np.ascontiguousarray(qry)
    ).cuda()


def _reference(points: torch.Tensor, queries: torch.Tensor, k: int):
    """float64 brute force with the (distance, index) total order, chunked over queries."""
    if points.ndim == 2:
        points, queries = points[None], queries[None]
    p = points.double()
    qs = queries.double()
    b, n, _ = p.shape
    kk = min(k, n)
    idx = torch.full((b, qs.shape[1], k), -1, dtype=torch.int32, device=p.device)
    dst = torch.full((b, qs.shape[1], k), float("inf"), dtype=torch.float32, device=p.device)
    chunk = max(1, (1 << 24) // max(1, n))
    ar = torch.arange(n, device=p.device, dtype=torch.float64)
    for bi in range(b):
        for i in range(0, qs.shape[1], chunk):
            qc = qs[bi, i : i + chunk]
            d = (qc[:, None, :] - p[bi][None]).square().sum(-1)
            thr = torch.topk(d, kk, dim=1, largest=False).values[:, -1:]
            key = torch.where(d < thr, -1.0, torch.where(d == thr, ar, float("inf")))
            sel = torch.topk(key, kk, dim=1, largest=False, sorted=False).indices
            ex = d.gather(1, sel)
            o1 = sel.argsort(dim=1)
            ex1, sel1 = ex.gather(1, o1), sel.gather(1, o1)
            o2 = ex1.argsort(dim=1, stable=True)
            idx[bi, i : i + chunk, :kk] = sel1.gather(1, o2).to(torch.int32)
            dst[bi, i : i + chunk, :kk] = ex1.gather(1, o2).float()
    return idx, dst


def _is_dyadic(x: torch.Tensor) -> bool:
    """True when every coordinate is an integer multiple of 2^-6: fp32 squared distances are exact."""
    y = x.double() * 64.0
    return bool(torch.all(y == y.round())) and bool(torch.all(y.abs() < 2048.0))


def _assert_exact(points, queries, k, result, *, rtol=1e-5):
    """Exact k nearest to fp32 rounding, strict on exact-tie lattices.

    Reported squared distances must match the exact float64 distance of the reported index
    to a relative 1e-5 (no absolute slack), rows must be sorted, the sorted distance multiset
    must match the float64 k nearest, indices must be unique and in range, and padding exact.
    Near-ties within the tolerance may come in either order. On a dyadic lattice every fp32
    distance is exact, so indices (ties to the lowest index) and distances must match bit
    for bit.
    """
    if points.ndim == 2:
        points, queries = points[None], queries[None]
    ref_idx, ref_d = _reference(points, queries, k)
    idx, d = result
    if idx.ndim == 2:
        idx, d = idx[None], d[None]
    b, n, _ = points.shape
    kk = min(k, n)
    if _is_dyadic(points) and _is_dyadic(queries):
        assert torch.equal(idx, ref_idx), "exact-tie lattice: indices must equal the reference"
        assert torch.equal(d, ref_d), "exact-tie lattice: distances must be the exact fp32 values"
        return
    assert torch.all(idx[..., kk:] == -1) and torch.all(torch.isinf(d[..., kk:]))
    vi = idx[..., :kk].long()
    assert torch.all(vi >= 0) and torch.all(vi < n)
    if kk > 1:
        srt = vi.sort(-1).values
        assert torch.all(srt[..., 1:] != srt[..., :-1]), "duplicate index in a row"
    got = d[..., :kk].double()
    p = points.double()
    gathered = torch.gather(p, 1, vi.reshape(b, -1, 1).expand(-1, -1, 3)).reshape(b, -1, kk, 3)
    exact = ((gathered - queries.double()[:, :, None, :]) ** 2).sum(-1)
    assert torch.all((got - exact).abs() <= rtol * exact), "distance != exact distance of index"
    if kk > 1:
        tol = rtol * got[..., 1:]
        assert torch.all(got[..., 1:] >= got[..., :-1] - tol), "row not sorted"
    ref = ref_d[..., :kk].double()
    assert torch.all((got - ref).abs() <= rtol * ref), "distance multiset != exact k nearest"


N_LARGE = 600_000


def _refined_shell(rng: np.random.Generator, n: int) -> np.ndarray:
    """A shell with local refinement: 70 % of the points in 40 small patches."""
    base = _car_shell(rng, n - (7 * n) // 10)
    centres = _car_shell(rng, 40)
    pick = rng.integers(0, 40, (7 * n) // 10)
    patch = centres[pick] + rng.standard_normal((len(pick), 3)).astype(np.float32) * 0.01
    pts = np.concatenate([base, patch.astype(np.float32)])
    return pts[rng.permutation(len(pts))]


LAYOUTS["refined"] = _refined_shell


@pytest.mark.parametrize(
    ("layout", "n", "q", "k", "subset"),
    [
        ("uniform", 1000, 300, 8, False),
        ("uniform", 5000, 7000, 8, False),
        ("uniform", 20_000, 500, 8, False),
        ("surface", 50_000, 5_000, 11, True),  # queries are points
        ("surface", 30_000, 4_000, 32, False),  # largest k
        ("clustered", 40_000, 3_000, 8, True),  # two scales 1e3 apart
        ("lattice", 30_000, 2_000, 8, True),  # exact ties: lowest index wins
        ("lattice", 30_000, 2_000, 1, True),  # k = 1 self hit at d2 = 0
    ],
)
def test_exact_across_layouts(layout, n, q, k, subset):
    points, queries = _case(layout, n, q, subset=subset)
    _assert_exact(points, queries, k, knn(points, queries, k))


def test_grid_queries_around_shell():
    """Regular grid queries over a box larger than the shell."""
    rng = np.random.default_rng(1)
    points = torch.from_numpy(_car_shell(rng, 60_000)).cuda()
    queries = torch.from_numpy(_grid(20_000)).cuda()
    for k in (1, 2, 8):
        _assert_exact(points, queries, k, knn(points, queries, k))


@pytest.mark.parametrize("k", [1, 2, 3, 5, 8, 16, 32])
def test_k_values(k):
    """A range of k on a small and a mid-size cloud."""
    for n, q in ((2_000, 400), (12_000, 1_500)):
        points, queries = _case("surface", n, q, seed=k)
        _assert_exact(points, queries, k, knn(points, queries, k))


@pytest.mark.parametrize(("n", "q", "k"), [(5, 64, 8), (1, 10, 1), (3, 500, 32), (4000, 700, 32)])
def test_padding_when_n_below_k_or_tiny(n, q, k):
    points, queries = _case("uniform", n, q)
    idx, d = knn(points, queries, k)
    _assert_exact(points, queries, k, (idx, d))
    kk = min(n, k)
    assert torch.all(idx[:, kk:] == -1) and torch.all(torch.isinf(d[:, kk:]))


def test_batched_equals_per_cloud():
    rng = np.random.default_rng(5)
    layouts = ["uniform", "surface", "clustered"]
    pts = torch.from_numpy(np.stack([LAYOUTS[lay](rng, 6_000) for lay in layouts])).cuda()
    qry = torch.from_numpy(np.stack([LAYOUTS[lay](rng, 900) for lay in layouts])).cuda()
    idx, d = knn(pts, qry, 8)
    for b in range(3):
        single = knn(pts[b], qry[b], 8)
        assert torch.equal(idx[b], single[0]) and torch.equal(d[b], single[1])
    _assert_exact(pts, qry, 8, (idx, d))


def test_batch_of_many_tiny_clouds():
    """A batch of many tiny clouds."""
    rng = np.random.default_rng(6)
    batch, n, q = 2_000, 4, 2
    pts = torch.from_numpy(rng.random((batch, n, 3), dtype=np.float32)).cuda()
    qry = torch.from_numpy(rng.random((batch, q, 3), dtype=np.float32)).cuda()
    idx, d = knn(pts, qry, 3)
    assert idx.shape == (batch, q, 3)
    _assert_exact(pts[:200], qry[:200], 3, (idx[:200], d[:200]))
    _assert_exact(pts[-3:], qry[-3:], 3, (idx[-3:], d[-3:]))


def test_deterministic_repeat_and_stream():
    points, queries = _case("clustered", 50_000, 8_000, subset=True)
    a = knn(points, queries, 8)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        b = knn(points * 1, queries, 8)
    stream.synchronize()
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_nan_points_are_never_neighbours():
    """NaN points never match."""
    rng = np.random.default_rng(9)
    pts_np = rng.random((5_000, 3), dtype=np.float32)
    pts_np[::7, 1] = np.nan
    points = torch.from_numpy(pts_np).cuda()
    queries = torch.from_numpy(rng.random((300, 3), dtype=np.float32)).cuda()
    idx, d = knn(points, queries, 8)
    finite = torch.from_numpy(np.isfinite(pts_np).all(1)).cuda()
    assert torch.all(finite[idx.long()])
    assert torch.all(torch.isfinite(d))
    ref_idx, _ = _reference(points[finite], queries, 8)
    remap = torch.nonzero(finite).squeeze(1).to(torch.int32)
    assert torch.equal(remap[ref_idx[0].long()], idx)


@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_inf_point_matches_cloud_without_it(bad):
    """One inf point in a 1e5 cloud is never returned; results equal the clean cloud's."""
    rng = np.random.default_rng(21)
    clean = rng.random((100_000, 3), dtype=np.float32)
    at = 31_337
    dirty = np.insert(clean, at, np.array([bad, 0.5, 0.5], dtype=np.float32), axis=0)
    queries = torch.from_numpy(rng.random((10_000, 3), dtype=np.float32)).cuda()
    ref_idx, ref_d = knn(torch.from_numpy(clean).cuda(), queries, 8)
    idx, d = knn(torch.from_numpy(dirty).cuda(), queries, 8)
    remap = torch.where(ref_idx >= at, ref_idx + 1, ref_idx)
    assert torch.equal(idx, remap)
    assert torch.equal(d, ref_d)


@pytest.mark.parametrize("n", [16, 6_000])
def test_non_finite_points_pad_rows(n):
    """With fewer finite points than k, non-finite points pad (-1, +inf)."""
    rng = np.random.default_rng(5)
    pts_np = np.full((n, 3), np.inf, dtype=np.float32)
    pts_np[1::2, 0] = -np.inf
    pts_np[2::3, 2] = np.nan
    live = [3, n // 2 + 1, n - 1]
    pts_np[live] = rng.random((3, 3), dtype=np.float32)
    queries = torch.from_numpy(rng.random((200, 3), dtype=np.float32)).cuda()
    idx, d = knn(torch.from_numpy(pts_np).cuda(), queries, 8)
    assert torch.all(idx[:, 3:] == -1) and torch.all(torch.isinf(d[:, 3:]))
    assert set(idx[:, :3].flatten().tolist()) <= set(live)
    assert torch.all(torch.isfinite(d[:, :3]))
    ref_idx, _ = _reference(torch.from_numpy(pts_np[live]).cuda(), queries, 3)
    assert torch.equal(
        torch.tensor(live, dtype=torch.int32, device="cuda")[ref_idx[0].long()], idx[:, :3]
    )


def test_empty_cloud_pads_with_inf():
    """N == 0: indices -1 and dists exactly +inf."""
    points = torch.empty(0, 3, device="cuda")
    queries = torch.rand(37, 3, device="cuda")
    idx, d = knn(points, queries, 5)
    assert idx.shape == (37, 5) and d.shape == (37, 5)
    assert torch.all(idx == -1)
    assert torch.all(d == float("inf"))
    idx_b, d_b = knn(torch.empty(2, 0, 3, device="cuda"), torch.rand(2, 9, 3, device="cuda"), 3)
    assert torch.all(idx_b == -1) and torch.all(d_b == float("inf"))


@pytest.mark.slow  # takes minutes on the native fallback
@pytest.mark.parametrize(
    ("layout", "q", "k", "subset"),
    [
        ("refined", 3_000, 1, True),  # dense patches, self hits
        ("refined", 3_000, 11, False),  # off-surface queries
        ("uniform", 3_000, 8, False),
        ("lattice", 3_000, 8, True),  # exact ties
        ("surface", 300, 8, False),
    ],
)
def test_large_cloud_exact(layout, q, k, subset):
    points, queries = _case(layout, N_LARGE, q, subset=subset)
    _assert_exact(points, queries, k, knn(points, queries, k))


@pytest.mark.slow  # takes minutes on the native fallback
@pytest.mark.parametrize("k", [1, 3, 8, 13, 32])
def test_large_cloud_grid_queries(k):
    """Grid queries around a refined shell."""
    rng = np.random.default_rng(31)
    points = torch.from_numpy(_refined_shell(rng, N_LARGE)).cuda()
    queries = torch.from_numpy(_grid(2_000)).cuda()
    _assert_exact(points, queries, k, knn(points, queries, k))


@pytest.mark.slow  # takes minutes on the native fallback
def test_large_cloud_lattice_ties():
    """Lattice queries over an exact-tie lattice: bit-exact indices (lowest index wins)."""
    rng = np.random.default_rng(32)
    pts = _lattice(rng, N_LARGE)
    qry = ((rng.integers(-200, 200, (1_500, 3))).astype(np.float32) / 64.0).astype(np.float32)
    points, queries = torch.from_numpy(pts).cuda(), torch.from_numpy(qry).cuda()
    _assert_exact(points, queries, 4, knn(points, queries, 4))


@pytest.mark.slow  # takes minutes on the native fallback
def test_large_cloud_batched_equals_per_cloud():
    """Batched large clouds, one with grid queries and one with queries on the
    cloud: rows equal per-cloud calls."""
    rng = np.random.default_rng(33)
    p0, p1 = _refined_shell(rng, N_LARGE), rng.random((N_LARGE, 3), dtype=np.float32)
    q0 = _grid(1_200)
    q1 = p1[rng.permutation(N_LARGE)[:1_200]]
    pts = torch.from_numpy(np.stack([p0, p1])).cuda()
    qry = torch.from_numpy(np.stack([q0, q1])).cuda()
    idx, d = knn(pts, qry, 8)
    for b in range(2):
        single = knn(pts[b], qry[b], 8)
        assert torch.equal(idx[b], single[0]) and torch.equal(d[b], single[1])
    _assert_exact(pts, qry, 8, (idx, d))


@pytest.mark.slow  # takes minutes on the native fallback
def test_large_cloud_matches_prefix_cloud():
    """Rows that only use points of a prefix of the cloud are bit-identical to
    the rows of a search over that prefix."""
    rng = np.random.default_rng(34)
    pts = _refined_shell(rng, N_LARGE)
    qry = torch.from_numpy(_car_shell(rng, 4_000)).cuda()
    big = torch.from_numpy(pts).cuda()
    small = big[: N_LARGE // 2 + N_LARGE // 4]
    i_big, d_big = knn(big, qry, 8)
    i_small, d_small = knn(small, qry, 8)
    same = torch.all(i_big < small.shape[0], dim=1)
    assert same.float().mean() > 0.05
    assert torch.equal(i_big[same], i_small[same]) and torch.equal(d_big[same], d_small[same])


@pytest.mark.slow  # takes minutes on the native fallback
def test_large_cloud_non_finite_points():
    """NaN / inf points are never neighbours; rows equal the clean cloud's
    (indices remapped)."""
    rng = np.random.default_rng(35)
    clean = _refined_shell(rng, N_LARGE)
    bad_at = np.sort(rng.choice(N_LARGE, 64, replace=False))
    dirty = clean.copy()
    dirty[bad_at[::2], 0] = np.nan
    dirty[bad_at[1::2], 1] = np.inf
    keep = np.ones(N_LARGE, bool)
    keep[bad_at] = False
    queries = torch.from_numpy(_car_shell(rng, 3_000)).cuda()
    ref_idx, ref_d = knn(torch.from_numpy(clean[keep]).cuda(), queries, 8)
    idx, d = knn(torch.from_numpy(dirty).cuda(), queries, 8)
    remap = torch.from_numpy(np.nonzero(keep)[0].astype(np.int32)).cuda()
    assert torch.equal(remap[ref_idx.long()], idx)
    assert torch.equal(d, ref_d)


@pytest.mark.slow  # takes minutes on the native fallback
def test_large_cloud_deterministic():
    points, queries = _case("refined", N_LARGE, 20_000)
    a = knn(points, queries, 8)
    b = knn(points, queries, 8)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


@pytest.mark.slow  # takes minutes on the native fallback
def test_many_queries_match_chunked_calls():
    rng = np.random.default_rng(36)
    q = 2_000_000
    clouds, queries = [], []
    for _ in range(2):
        pts = _refined_shell(rng, N_LARGE)
        near = pts[rng.integers(0, N_LARGE, q - 200_000)]
        near = near + rng.standard_normal(near.shape).astype(np.float32) * 1e-3
        clouds.append(pts)
        queries.append(np.concatenate([near, _grid(200_000)]).astype(np.float32))
    pts = torch.from_numpy(np.stack(clouds)).cuda()
    qry = torch.from_numpy(np.stack(queries)).cuda()
    idx, d = knn(pts, qry, 8)
    chunk = 500_000
    for b in range(2):
        for s0 in range(0, q, chunk):
            ci, cd = knn(pts[b], qry[b, s0 : s0 + chunk], 8)
            assert torch.equal(idx[b, s0 : s0 + chunk], ci)
            assert torch.equal(d[b, s0 : s0 + chunk], cd)
    sel = torch.from_numpy(rng.choice(q, 3_000, replace=False)).cuda()
    _assert_exact(pts[0], qry[0, sel], 8, (idx[0, sel], d[0, sel]))
