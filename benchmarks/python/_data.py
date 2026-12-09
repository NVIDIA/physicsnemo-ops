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

"""Problem generators and case tables shared by all benchmarks.

Quick-vs-full selection happens HERE, once: PNO_BENCH_FULL=1 widens every
axis (big shapes, extra dtypes/profiles, optional peers' full matrices).
Quick defaults are sized so each op family finishes in seconds.

Problem sizes (PNO_BENCH_SIZE):

* ``backend``: the default sizes, for the compiled backend.
* ``native``: the framework neighbour searches are slower than the backend,
  so knn / radius cases are capped at ``PAIR_BUDGET`` (query,
  point) pairs. Chosen automatically when the backend is not in use.
* ``smoke``: tiny cases and few rounds, every op family in seconds; for a
  quick check, not for numbers.

Use the same size for both runs of a backend vs native comparison (e.g.
``PNO_BENCH_SIZE=native``) so both measure the same cases.
"""

from __future__ import annotations

import functools
import os

import numpy as np

FULL = os.environ.get("PNO_BENCH_FULL") == "1"


def _size_tier() -> str:
    tier = os.environ.get("PNO_BENCH_SIZE", "auto")
    if tier == "auto":
        from physicsnemo_ops import _backend

        return "backend" if _backend.enabled() else "native"
    if tier not in ("smoke", "native", "backend"):
        raise ValueError(f"PNO_BENCH_SIZE must be auto, smoke, native or backend, got {tier!r}")
    return tier


SIZE = _size_tier()
SMOKE = SIZE == "smoke"
NATIVE_SIZES = SIZE in ("native", "smoke")
# Budget per knn / radius call without the backend, in (query, point) pairs.
PAIR_BUDGET = {"smoke": 10_000_000, "native": 50_000_000}.get(SIZE)


def _within_budget(pairs: int) -> bool:
    return PAIR_BUDGET is None or pairs <= PAIR_BUDGET


# Consecutive parametrized entries reuse the same case with a different impl;
# regenerating 100+ MB of random data each time dominates suite wall clock.
# Callers must NOT mutate returned arrays (they don't: inputs are read-only).
_cache = functools.lru_cache(maxsize=2)


def _select(table, quick_keys):
    """Table order preserved; quick mode keeps only quick_keys."""
    return list(table) if FULL else [k for k in table if k in quick_keys]


# ---------------------------------------------------------------- segment ops


def _uniform(rng, n, s):
    return rng.integers(0, s, size=n, dtype=np.int64)


def _zipf(rng, n, s):
    # A few hot segments + long tail: models mesh/graph degree skew.
    return np.minimum(rng.zipf(1.5, size=n) - 1, s - 1).astype(np.int64)


def _clustered(rng, n, s, spread=32.0):
    # Mesh-realistic: cells.flatten()-style ids walk the point range with
    # local scatter — nearby rows hit nearby segments.
    centers = np.arange(n, dtype=np.float64) * (s / n)
    ids = np.rint(centers + rng.normal(0.0, spread, n)).astype(np.int64)
    return np.clip(ids, 0, s - 1)


# Segment-id profiles:
#   spread   — many segments, uniform ids
#   dense  — everything funnels into 64 segments
#   zipf      — power-law ids (skewed hot segments)
#   clustered — mesh-like locality (nearby rows -> nearby segments)
ID_PROFILES = {
    "spread": (lambda n: max(n // 8, 1), _uniform),
    "dense": (lambda n: 64, _uniform),
    "zipf": (lambda n: max(n // 8, 1), _zipf),
    "clustered": (lambda n: max(n // 8, 1), _clustered),
}

# (N, C) pairs (not a cross product: bounds device memory; the largest cell
# is 1e8 x 8 f32 = 3.2 GB).
SHAPES = {
    "1e4x64": (10_000, 64),
    "1e6x8": (1_000_000, 8),
    "1e6x64": (1_000_000, 64),
    "1e8x8": (100_000_000, 8),
}

DISPATCH_SHAPE = (1024, 1)

SEGMENT_SHAPES = ["1e4x64"] if SMOKE else _select(SHAPES, ("1e6x8", "1e6x64"))
SEGMENT_PROFILES = ["spread"] if SMOKE else _select(ID_PROFILES, ("spread", "zipf", "clustered"))
SEGMENT_DTYPES = ["float32", "float16"] if FULL else ["float32"]
# Feature counts for the 16-bit rows.
SEGMENT_HALF_COLS = [8, 64] if FULL else [8]
SEGMENT_HALF_PROFILES = ["spread", "clustered"]
# jax/cupy measure frontend overhead, not scaling (the torch benchmarks cover
# that), so their matrix stays 1e6-bounded even in full mode — three framework
# pools cannot all hold 1e8 buffers on one device.
ALT_FRONTEND_SHAPES = ["1e6x8", "1e6x64"] if FULL else ["1e6x8"]
ALT_FRONTEND_PROFILES = SEGMENT_PROFILES if FULL else ["spread"]


@_cache
def make_problem_cols(n: int, c: int, profile: str, seed: int = 0):
    """Like make_problem but with explicit (n, c); float32 data (cast by the caller)."""
    rng = np.random.default_rng(seed)
    n_segments_fn, id_fn = ID_PROFILES[profile]
    s = n_segments_fn(n)
    return (
        rng.standard_normal((n, c)).astype(np.float32),
        id_fn(rng, n, s).astype(np.int64),
        s,
    )


def make_problem(shape_key: str, profile: str, dtype: str, seed: int = 0):
    """Build (data [N, C], segment_ids [N] int64, num_segments) as numpy arrays."""
    n, c = SHAPES[shape_key]
    segments_of, sampler = ID_PROFILES[profile]
    num_segments = segments_of(n)
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((n, c)).astype(dtype)
    ids = sampler(rng, n, num_segments)
    return data, ids, num_segments


# ------------------------------------------------------------ CSR reductions

# (num_elements, feature_size, segment-length profile)
CSR_CASES = {
    "6e5x3-valence6": (600_000, 3, "uniform6"),  # CPU-stream size
    "6e6x3-valence6": (6_000_000, 3, "uniform6"),
    "3e6x8-radius32": (3_200_000, 8, "uniform32"),
    "1e7x8-skewed": (10_000_000, 8, "skewed"),
    "1e6x64-valence6": (1_000_000, 64, "uniform6"),
}

CSR_OPS = ("sum", "mean", "var", "min")
CSR_OPS_SEL = list(CSR_OPS) if FULL else ["sum", "min"]
CSR_CASES_SEL = _select(CSR_CASES, ("6e6x3-valence6", "3e6x8-radius32"))
CSR_CPU_CASES = ["6e5x3-valence6"]


@_cache
def make_csr_problem(case_key: str, dtype: str, seed: int = 0):
    """Build (values [E, C], offsets [S+1] int64) as numpy arrays."""
    num_elements, c, profile = CSR_CASES[case_key]
    rng = np.random.default_rng(seed)
    values = rng.standard_normal((num_elements, c)).astype(dtype)
    if profile == "uniform6":
        lengths = rng.poisson(6, num_elements // 6)
    elif profile == "uniform32":
        lengths = rng.integers(0, 65, num_elements // 32)  # 0..64, mean 32; some empty
    else:  # skewed: zipf lengths with one huge segment
        lengths = rng.zipf(1.5, num_elements // 64).clip(max=100_000)
        lengths[0] = num_elements // 10
    offsets = np.concatenate([[0], np.cumsum(lengths)]).clip(max=num_elements)
    offsets = np.concatenate([offsets[offsets < num_elements], [num_elements]])
    return values, offsets.astype(np.int64)


# ------------------------------------------------------------- radius search

# (num_points, num_queries, radius, max_neighbors, layout); layouts are
# RADIUS_LAYOUTS keys (defined with the point-cloud generators below).
# Case families:
#   small/medium   — uniform unit-cube clouds
#   tiny/fewq      — tiny clouds and few-query searches
#   geotransolver  — GeoTransolver context projector: 300k surface points
#                    gathered onto 65k latent queries (r x K sweep in full)
#   domino-grid    — DoMINO geometry representation: car-like surface points,
#                    regular-grid queries over a box 1.2x the point bbox
RADIUS_CASES = {
    "small-p4096-q2048-r0p05-k32": (4096, 2048, 0.05, 32, "uniform"),
    "medium-p16384-q8192-r0p05-k32": (16384, 8192, 0.05, 32, "uniform"),
    "tiny-p1024-q1024-r0p05-k16": (1024, 1024, 0.05, 16, "uniform"),
    "fewq-p16384-q122-r0p05-k16": (16384, 122, 0.05, 16, "uniform"),
    "geotransolver-p300k-q65k-r0p05-k16": (300_000, 65_536, 0.05, 16, "uniform"),
    "geotransolver-p100k-q100k-r0p01-k8": (100_000, 100_000, 0.01, 8, "uniform"),
}
RADIUS_CASES.update(
    {
        f"geotransolver-p300k-q65k-{r_label}-k{k}": (300_000, 65_536, r, k, "uniform")
        for r_label, r in (("r0p01", 0.01), ("r0p05", 0.05), ("r0p25", 0.25), ("r1p0", 1.0))
        for k in (4, 8, 16, 64)
        if not (r_label == "r0p05" and k == 16)  # already listed above
    }
)
RADIUS_CASES["domino-grid-p300k-q131k-r0p1-k32"] = (300_000, 131_072, 0.1, 32, "grid2surface")
RADIUS_CASES_SEL = _select(
    RADIUS_CASES,
    (
        "small-p4096-q2048-r0p05-k32",
        "medium-p16384-q8192-r0p05-k32",
        "tiny-p1024-q1024-r0p05-k16",
        "fewq-p16384-q122-r0p05-k16",
        "geotransolver-p300k-q65k-r0p05-k16",
    ),
)
RADIUS_CASES_SEL = [
    c for c in RADIUS_CASES_SEL if _within_budget(RADIUS_CASES[c][0] * RADIUS_CASES[c][1])
]
# Only the small case runs on the CPU stream.
RADIUS_CPU_CASES = ["small-p4096-q2048-r0p05-k32"]
# Sample-mode variants (full mode only) of a case where every query finds far
# more than K points inside its ball.
# name -> (RADIUS_CASES key, sample mode)
RADIUS_SAMPLE_CASES = {
    "geotransolver-p300k-q65k-r0p05-k16-volume": ("geotransolver-p300k-q65k-r0p05-k16", "volume"),
}


# ---------------------------------------------------------------- unique rows

# (n_rows, c, index_bound, duplication factor)
UNIQUE_CASES = {
    "6e6x2-edges": (6_000_000, 2, 1_000_000, 6),
    "1e6x3-faces": (1_000_000, 3, 200_000, 4),
    "1e5x2-small": (100_000, 2, 20_000, 6),
}
UNIQUE_CASES_SEL = _select(UNIQUE_CASES, ("6e6x2-edges", "1e5x2-small"))
UNIQUE_CPU_CASES = ["1e6x3-faces"] if FULL else ["1e5x2-small"]


@_cache
def make_rows(case_key: str, seed: int = 0):
    """Build duplicated integer rows shaped like mesh index tuples."""
    n, c, bound, dup = UNIQUE_CASES[case_key]
    rng = np.random.default_rng(seed)
    base = rng.integers(0, bound, (max(n // dup, 1), c))
    rows = base[rng.integers(0, base.shape[0], n)]
    return rows.astype(np.int64), bound


# ------------------------------------------------------------------------ knn

CAR_HALF = np.array([2.0, 0.8, 0.6], dtype=np.float32)


def _car_surface(rng, n):
    v = rng.standard_normal((n, 3)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
    r = np.sum(np.abs(v / CAR_HALF) ** 4, axis=1, keepdims=True) ** -0.25
    return (v * r + rng.standard_normal((n, 3)) * 0.004).astype(np.float32)


def _grid(n, lo=None, hi=None):
    """Regular grid of (at most) n points over [lo, hi] (default: the 4x car box)."""
    if lo is None:
        lo, hi = -CAR_HALF * 4, CAR_HALF * 4
    aspect = hi - lo
    scale = (n / np.prod(aspect)) ** (1.0 / 3.0)
    dims = np.maximum((aspect * scale).astype(int), 2)
    axes = [np.linspace(lo[a], hi[a], dims[a], dtype=np.float32) for a in range(3)]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return np.ascontiguousarray(g[:n])


def _grid_over_bbox(points, q, pad=1.2):
    """Regular grid of q points over the point bounding box scaled by pad about its center."""
    lo, hi = points.min(axis=0), points.max(axis=0)
    center, half = 0.5 * (lo + hi), 0.5 * (hi - lo) * pad
    return _grid(q, (center - half).astype(np.float32), (center + half).astype(np.float32))


def _uniform_cloud(rng, n):
    return rng.random((n, 3), dtype=np.float32)


def _refined_surface(rng, n):
    """CFD-like refined car shell.

    70 % of the points sit in 40 small patches on the car shell, so the point
    density varies strongly across the surface.
    """
    base = _car_surface(rng, n - (7 * n) // 10)
    centres = _car_surface(rng, 40)
    pick = rng.integers(0, 40, (7 * n) // 10)
    patch = centres[pick] + rng.standard_normal((len(pick), 3)).astype(np.float32) * 0.01
    pts = np.concatenate([base, patch.astype(np.float32)])
    return pts[rng.permutation(len(pts))]


def _refined_self(rng, n_and_q):
    """Points and a self-sampled query subset of the same refined shell."""
    n, q = n_and_q
    pts = _refined_surface(rng, n)
    return pts, pts[rng.permutation(n)[:q]]


def _wall_volume(rng, q):
    """Wall-distance queries: volume nodes in the 2x car box, off the shell."""
    return (rng.random((q, 3), dtype=np.float32) * 2 - 1) * (CAR_HALF * 2)


# case -> (points generator, queries generator)
KNN_LAYOUTS = {
    "uniform": (_uniform_cloud, _uniform_cloud),
    "surface": (_car_surface, _car_surface),
    "grid2surface": (_car_surface, lambda rng, q: _grid(q)),
    # Refined surface meshes: queries sampled from the shell itself, and
    # wall-distance queries from the surrounding volume.
    "refined": None,  # self-sampled: built by make_knn_problem via _refined_self
    "refined-wall": (_refined_surface, _wall_volume),
}
# refined / refined-wall run at every size except smoke.
KNN_CASES_SEL = (
    ["uniform"]
    if SMOKE
    else list(KNN_LAYOUTS)
    if FULL
    else ["uniform", "surface", "refined", "refined-wall"]
)
# Large self kNN on the refined shell; full mode only.
KNN_LARGE_N = 8_000_000
KNN_LARGE_K = 7

# radius case layout -> (points generator(rng, n), queries generator(rng, q, points))
RADIUS_LAYOUTS = {
    "uniform": (_uniform_cloud, lambda rng, q, points: _uniform_cloud(rng, q)),
    "grid2surface": (_car_surface, lambda rng, q, points: _grid_over_bbox(points, q)),
}


@_cache
def make_radius_problem(case_key: str, seed: int = 0):
    """Build (points [n,3], queries [q,3]) float32 numpy arrays for a RADIUS_CASES key."""
    n, q, _radius, _k, layout = RADIUS_CASES[case_key]
    gen_pts, gen_qry = RADIUS_LAYOUTS[layout]
    rng = np.random.default_rng(seed)
    points = np.ascontiguousarray(gen_pts(rng, n))
    return points, np.ascontiguousarray(gen_qry(rng, q, points))


KNN_KS = [1, 8, 32] if FULL else [8]
# Points = queries per cloud; native / smoke stay within PAIR_BUDGET.
KNN_N = {"smoke": 2_048, "native": 7_000}.get(SIZE, 1_000_000)
# Points = queries for the CPU stream.
KNN_CPU_N = {"smoke": 2_048, "native": 4_096}.get(SIZE, 1_000_000 if FULL else 100_000)
# Batched clouds: (B clouds, N points each, Q queries each).
KNN_BATCH_CASES = (
    [(16, 2_000, 256), (8, 50_000, 5_000), (64, 2_000, 256), (4, 200_000, 20_000)]
    if FULL
    else [(16, 2_000, 256), (8, 50_000, 5_000)]
)
KNN_BATCH_CASES = [c for c in KNN_BATCH_CASES if _within_budget(c[0] * c[1] * c[2])]
KNN_BATCH_K = 3


@_cache
def make_knn_problem(layout: str, n: int, q: int, seed: int = 0):
    """Build (points [n,3], queries [q,3]) float32 numpy arrays."""
    rng = np.random.default_rng(seed)
    if layout == "refined":
        pts, qry = _refined_self(rng, (n, q))
        return np.ascontiguousarray(pts), np.ascontiguousarray(qry)
    gen_pts, gen_qry = KNN_LAYOUTS[layout]
    return np.ascontiguousarray(gen_pts(rng, n)), np.ascontiguousarray(gen_qry(rng, q))


@_cache
def make_knn_batch(layout: str, batch: int, n: int, q: int, seed: int = 0):
    """Build (points [batch,n,3], queries [batch,q,3]) of independent clouds."""
    gen_pts, gen_qry = KNN_LAYOUTS[layout]
    rng = np.random.default_rng(seed)
    pts = np.stack([gen_pts(rng, n) for _ in range(batch)])
    qry = np.stack([gen_qry(rng, q) for _ in range(batch)])
    return np.ascontiguousarray(pts), np.ascontiguousarray(qry)


# ---------------------------------------------------- farthest_point_sampling

# (layout, points, samples). The refined shell at N = 4 * samples is the
# shape of a remeshing call.
_FPS_LAYOUTS = {"uniform": _uniform_cloud, "refined": _refined_surface}
FPS_CASES = (
    [("uniform", 2_048, 256)]
    if SMOKE
    else [("uniform", 4_096, 512), ("uniform", 100_000, 4_096), ("refined", 400_000, 100_000)]
    + ([("uniform", 1_000_000, 16_384), ("refined", 2_000_000, 500_000)] if FULL else [])
)
FPS_BATCH_CASES = [(4, 1_024, 128)] if SMOKE else [(64, 4_096, 512)]


@_cache
def make_fps_cloud(layout: str, n: int, batch: int = 1, seed: int = 0):
    """Float32 clouds ``(batch, n, 3)`` of one layout."""
    rng = np.random.default_rng(seed)
    return np.stack([_FPS_LAYOUTS[layout](rng, n) for _ in range(batch)])


# ------------------------------------------------------------------- sdf

# Meshes: car-like superellipsoid icospheres (tests/support/sdf_meshes.py); faces =
# 20 * 4**level. Query sets: a surface-sized grid (128x64x64), a volume-sized
# grid (256x96x64, full mode), a scattered volume sample (8k) and 200k mixed
# surface+volume points.
SDF_MESHES = {"car-82k": (6, "watertight"), "car-1.3M": (8, "watertight")}
SDF_MESHES_SEL = list(SDF_MESHES) if FULL else ["car-82k"]
SDF_QUERIES = {
    "grid128x64x64": ("grid", (128, 64, 64)),
    "grid256x96x64": ("grid", (256, 96, 64)),
    "scatter8k": ("scatter", 8192),
    "mixed200k": ("mixed", 200_000),
}
SDF_QUERIES_SEL = list(SDF_QUERIES) if FULL else ["grid128x64x64", "scatter8k", "mixed200k"]
SDF_SIGNS = ["pseudo_normal", "winding_number"]


def _sdf_meshes():
    import importlib.util
    import sys
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "tests" / "support" / "sdf_meshes.py"
    spec = importlib.util.spec_from_file_location("_sdf_meshes", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("_sdf_meshes", mod)
    spec.loader.exec_module(mod)
    return mod


@_cache
def make_sdf_mesh(name: str):
    """Build (vertices [V,3] f32, faces [F,3] i32) for an SDF_MESHES key."""
    level, variant = SDF_MESHES[name]
    return _sdf_meshes().make_car_mesh(level, variant)


@_cache
def make_sdf_queries(name: str, seed: int = 0):
    """Build [Q,3] float32 query points for an SDF_QUERIES key."""
    kind, arg = SDF_QUERIES[name]
    m = _sdf_meshes()
    rng = np.random.default_rng(seed)
    if kind == "grid":
        lo, hi = -m.CAR_HALF * 1.2, m.CAR_HALF * 1.2
        axes = [np.linspace(lo[a], hi[a], arg[a], dtype=np.float32) for a in range(3)]
        g = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        return np.ascontiguousarray(g.astype(np.float32))
    if kind == "scatter":
        return m.car_box_points(rng, arg)
    surface = (
        _car_surface(rng, arg // 2) + rng.standard_normal((arg // 2, 3)).astype(np.float32) * 0.02
    )
    volume = m.car_box_points(rng, arg - arg // 2)
    return np.ascontiguousarray(np.concatenate([surface, volume]).astype(np.float32))
