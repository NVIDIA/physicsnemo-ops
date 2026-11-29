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

"""Triangle-mesh generators and the fp64 brute-force SDF oracle shared by the
sdf tests and benchmarks (numpy only; ported from physicsnemo's test meshes)."""

from __future__ import annotations

import math

import numpy as np

L_PRISM_HEIGHT = 0.6
CAR_HALF = np.array([2.0, 0.8, 0.6], dtype=np.float64)


def tetrahedron() -> tuple[np.ndarray, np.ndarray]:
    """physicsnemo's tetrahedron fixture: 12 vertices, 4 outward faces."""
    v = np.array(
        [
            [0, 0, 0],
            [0, 1, 0],
            [1, 0, 0],
            [0, 0, 0],
            [1, 0, 0],
            [0, 0, 1],
            [0, 0, 0],
            [0, 0, 1],
            [0, 1, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
        ],
        dtype=np.float32,
    )
    return v, np.arange(12, dtype=np.int32).reshape(4, 3)


def uv_sphere(n_rings: int = 40, n_segments: int = 80, open_south: bool = False):
    """Unit UV sphere; ``open_south`` drops the south fan (non-watertight)."""
    phi = np.linspace(0, math.pi, n_rings + 2)[1:-1]
    theta = np.linspace(0, 2 * math.pi, n_segments + 1)[:-1]
    pg, tg = np.meshgrid(phi, theta, indexing="ij")
    ring = np.stack([np.sin(pg) * np.cos(tg), np.sin(pg) * np.sin(tg), np.cos(pg)], -1)
    vertices = np.concatenate([[[0.0, 0.0, 1.0]], ring.reshape(-1, 3), [[0.0, 0.0, -1.0]]])
    south = n_rings * n_segments + 1
    j = np.arange(n_segments)
    jn = (j + 1) % n_segments
    north = np.stack([np.zeros_like(j), 1 + j, 1 + jn], 1)
    r = np.arange(n_rings - 1)[:, None]
    base = 1 + r * n_segments
    p00, p01 = base + j, base + jn
    p10, p11 = p00 + n_segments, p01 + n_segments
    body = np.stack([np.stack([p00, p10, p11], -1), np.stack([p00, p11, p01], -1)], 2)
    faces = [north, body.reshape(-1, 3)]
    if not open_south:
        last = south - n_segments
        faces.append(np.stack([last + j, np.full_like(j, south), last + jn], 1))
    return vertices.astype(np.float32), np.concatenate(faces).astype(np.int32)


def l_prism_inside(points: np.ndarray) -> np.ndarray:
    """Strict interior of the thin L-prism (physicsnemo ``_l_prism_inside``)."""
    x, y, z = points[..., 0], points[..., 1], points[..., 2]
    in_z = (z > 0) & (z < L_PRISM_HEIGHT)
    bottom = (x > 0) & (x < 1.0) & (y > 0) & (y < 0.5)
    top_left = (x > 0) & (x < 0.5) & (y > 0) & (y < 1.0)
    return in_z & (bottom | top_left)


def l_prism() -> tuple[np.ndarray, np.ndarray]:
    """Watertight outward L-prism with a reflex edge (12 vertices, 20 faces)."""
    corners = np.array([[0, 0], [1, 0], [1, 0.5], [0.5, 0.5], [0.5, 1], [0, 1]], dtype=np.float64)
    bottom = np.concatenate([corners, np.zeros((6, 1))], 1)
    top = np.concatenate([corners, np.full((6, 1), L_PRISM_HEIGHT)], 1)
    vertices = np.concatenate([bottom, top])
    faces = [
        [0, 1, 2],
        [0, 2, 3],
        [0, 3, 4],
        [0, 4, 5],
        [6, 7, 8],
        [6, 8, 9],
        [6, 9, 10],
        [6, 10, 11],
    ]
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)]:
        faces += [[a, b, b + 6], [a, b + 6, a + 6]]
    faces = np.array(faces, dtype=np.int64)
    tri = vertices[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    centroids = tri.mean(1)
    inward = l_prism_inside(centroids + 1e-4 * normals)
    faces[inward] = faces[inward][:, [0, 2, 1]]
    return vertices.astype(np.float32), faces.astype(np.int32)


def l_prism_thick(thickness: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Watertight outward thick L-prism: hexagon cross-section with a reflex corner."""
    boundary = np.array([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]], dtype=np.float64)
    n = boundary.shape[0]
    bottom = np.concatenate([boundary, np.zeros((n, 1))], 1)
    top = np.concatenate([boundary, np.full((n, 1), thickness)], 1)
    vertices = np.concatenate([bottom, top])
    bottom_cap = [[0, i + 1, i] for i in range(1, n - 1)]
    top_cap = [[n, n + i, n + i + 1] for i in range(1, n - 1)]
    walls = [
        tri
        for i in range(n)
        for tri in ([i, (i + 1) % n, n + (i + 1) % n], [i, n + (i + 1) % n, n + i])
    ]
    return vertices.astype(np.float32), np.array(bottom_cap + top_cap + walls, dtype=np.int32)


def inside_l_thick(points: np.ndarray, thickness: float = 1.0) -> np.ndarray:
    """Closed interior of ``l_prism_thick``."""
    x, y, z = points[..., 0], points[..., 1], points[..., 2]
    in_z = (z >= 0) & (z <= thickness)
    in_xy = ((x >= 0) & (x <= 2) & (y >= 0) & (y <= 1)) | (
        (x >= 0) & (x <= 1) & (y >= 1) & (y <= 2)
    )
    return in_z & in_xy


def l_prism_probe_grid(thickness: float = 1.0) -> np.ndarray:
    """Dense probe grid straddling the thick L-prism, shifted off exact ties."""
    g = np.linspace(-0.5, 2.5, 31) + 0.0137
    z = np.linspace(-0.4, thickness + 0.4, 13) + 0.0071
    gx, gy, gz = np.meshgrid(g, g, z, indexing="ij")
    return np.stack([gx, gy, gz], -1).reshape(-1, 3).astype(np.float32)


def icosphere(level: int) -> tuple[np.ndarray, np.ndarray]:
    """Unit icosphere with ``20 * 4**level`` faces, outward winding, welded."""
    t = (1 + math.sqrt(5)) / 2
    v = np.array(
        [
            [-1, t, 0],
            [1, t, 0],
            [-1, -t, 0],
            [1, -t, 0],
            [0, -1, t],
            [0, 1, t],
            [0, -1, -t],
            [0, 1, -t],
            [t, 0, -1],
            [t, 0, 1],
            [-t, 0, -1],
            [-t, 0, 1],
        ],
        dtype=np.float64,
    )
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    f = np.array(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ],
        dtype=np.int64,
    )
    for _ in range(level):
        edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        key = np.sort(edges, axis=1)
        uniq, inv = np.unique(key, axis=0, return_inverse=True)
        mid = v[uniq[:, 0]] + v[uniq[:, 1]]
        mid /= np.linalg.norm(mid, axis=1, keepdims=True)
        base = v.shape[0]
        m = inv.reshape(3, -1).T + base  # midpoint ids per face: (01, 12, 20)
        v = np.concatenate([v, mid])
        a, b, c = f[:, 0], f[:, 1], f[:, 2]
        m01, m12, m20 = m[:, 0], m[:, 1], m[:, 2]
        f = np.concatenate(
            [
                np.stack([a, m01, m20], 1),
                np.stack([m01, b, m12], 1),
                np.stack([m20, m12, c], 1),
                np.stack([m01, m12, m20], 1),
            ]
        )
    return v, f


def make_car_mesh(level: int, variant: str = "watertight", seed: int = 0):
    """
    Car-like superellipsoid triangle mesh.

    ``watertight``: closed icosphere warped by the superellipsoid radius.
    ``open``: the front (``x > 0.9 * half_x``) faces removed.
    ``disparity``: the watertight car plus the 12 huge triangles of its 1.05x
    bounding box (bimodal triangle sizes; not a solid).
    """
    v, f = icosphere(level)
    r = np.sum(np.abs(v / CAR_HALF) ** 4, axis=1, keepdims=True) ** -0.25
    v = v * r
    if variant == "open":
        centroid_x = v[f].mean(1)[:, 0]
        f = f[centroid_x <= 0.9 * CAR_HALF[0]]
    elif variant == "disparity":
        lo, hi = v.min(0) * 1.05, v.max(0) * 1.05
        corners = np.array(
            [
                [
                    lo[0] if i & 1 == 0 else hi[0],
                    lo[1] if i & 2 == 0 else hi[1],
                    lo[2] if i & 4 == 0 else hi[2],
                ]
                for i in range(8)
            ]
        )
        box_faces = np.array(
            [
                [0, 1, 3],
                [0, 3, 2],
                [4, 6, 7],
                [4, 7, 5],
                [0, 4, 5],
                [0, 5, 1],
                [2, 3, 7],
                [2, 7, 6],
                [0, 2, 6],
                [0, 6, 4],
                [1, 5, 7],
                [1, 7, 3],
            ]
        )
        f = np.concatenate([f, box_faces + v.shape[0]])
        v = np.concatenate([v, corners])
    elif variant != "watertight":
        raise ValueError(variant)
    return v.astype(np.float32), f.astype(np.int32)


def car_surface_points(rng: np.random.Generator, n: int) -> np.ndarray:
    """Points on the car superellipsoid surface (uniform directions, exact radius)."""
    d = rng.standard_normal((n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    r = np.sum(np.abs(d / CAR_HALF) ** 4, axis=1, keepdims=True) ** -0.25
    return (d * r).astype(np.float32)


def car_box_points(rng: np.random.Generator, n: int, pad: float = 1.2) -> np.ndarray:
    """Uniform points over the car's bounding box scaled by ``pad``."""
    lo, hi = -CAR_HALF * pad, CAR_HALF * pad
    return (lo + (hi - lo) * rng.random((n, 3))).astype(np.float32)


# ------------------------------------------------------------------- oracle


def _closest_on_triangles(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray):
    """Ericson closest point of one query against every triangle (fp64)."""
    ab, ac, ap = b - a, c - a, p - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    with np.errstate(divide="ignore", invalid="ignore"):
        v_ab = np.nan_to_num(d1 / (d1 - d3))
        w_ac = np.nan_to_num(d2 / (d2 - d6))
        w_bc = np.nan_to_num((d4 - d3) / ((d4 - d3) + (d5 - d6)))
        s = va + vb + vc
        v_in = np.nan_to_num(vb / s)
        w_in = np.nan_to_num(vc / s)
    point = a + ab * v_in[:, None] + ac * w_in[:, None]
    feature = np.zeros(a.shape[0], np.int32)
    degenerate = ~(s > 0)
    for cond, cand, code in (
        ((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), b + (c - b) * w_bc[:, None], 2),
        ((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * w_ac[:, None], 3),
        ((d6 >= 0) & (d5 <= d6), c, 6),
        ((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * v_ab[:, None], 1),
        ((d3 >= 0) & (d4 <= d3), b, 5),
        ((d1 <= 0) & (d2 <= 0), a, 4),
    ):
        point = np.where(cond[:, None], cand, point)
        feature = np.where(cond, code, feature)
    # Degenerate (zero-area) triangles: closest point on the three segments.
    if degenerate.any():
        best_d2 = np.full(a.shape[0], np.inf)
        for u, w, ef, vf0, vf1 in ((a, b, 1, 4, 5), (b, c, 2, 5, 6), (c, a, 3, 6, 4)):
            uw = w - u
            den = np.einsum("ij,ij->i", uw, uw)
            with np.errstate(divide="ignore", invalid="ignore"):
                t = np.clip(np.nan_to_num(np.einsum("ij,ij->i", p - u, uw) / den), 0, 1)
            t = np.where(den > 0, t, 0.0)
            cand = u + uw * t[:, None]
            d2c = np.sum((p - cand) ** 2, 1)
            code = np.where(t <= 0, vf0, np.where(t >= 1, vf1, ef))
            take = degenerate & (d2c < best_d2)
            best_d2 = np.where(take, d2c, best_d2)
            point = np.where(take[:, None], cand, point)
            feature = np.where(take, code, feature)
    return point, feature


def winding_number(vertices, faces, points):
    """Exact generalized winding number of every point (fp64 solid-angle sum)."""
    a, b, c = (vertices[faces[:, k]].astype(np.float64) for k in range(3))
    out = np.empty(len(points))
    for i, p in enumerate(points.astype(np.float64)):
        qa, qb, qc = a - p, b - p, c - p
        la = np.linalg.norm(qa, axis=1, keepdims=True)
        lb = np.linalg.norm(qb, axis=1, keepdims=True)
        lc = np.linalg.norm(qc, axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            qa, qb, qc = qa / la, qb / lb, qc / lc
            num = np.einsum("ij,ij->i", qa, np.cross(qb - qa, qc - qa))
            den = 1 + np.einsum("ij,ij->i", qa, qb) + np.einsum("ij,ij->i", qa, qc)
            den = den + np.einsum("ij,ij->i", qb, qc)
            out[i] = np.nansum(2 * np.arctan2(num, den)) / (4 * math.pi)
    return out


def sdf_reference(vertices, faces, points, max_dist=np.inf, sign="winding_number", chunk=4096):
    """
    fp64 brute-force reference: exact closest point (ties broken
    deterministically), sign from the exact winding number (default) or
    unsigned.

    Returns ``(sdf, closest, face, feature)`` with the miss sentinels applied.
    """
    v = np.asarray(vertices, np.float64)
    f = np.asarray(faces, np.int64).reshape(-1, 3)
    pts = np.asarray(points, np.float64).reshape(-1, 3)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = pts.shape[0]
    sdf = np.empty(n)
    closest = np.empty((n, 3))
    face = np.empty(n, np.int64)
    feature = np.empty(n, np.int32)
    dim_of = lambda feat: np.where(feat >= 4, 0, np.where(feat >= 1, 1, 2))
    for i in range(n):
        p = pts[i]
        cp, feat = _closest_on_triangles(p, a, b, c)
        d2 = np.sum((p - cp) ** 2, 1)
        order = np.lexsort((np.arange(f.shape[0]), dim_of(feat), d2))
        best = order[0]
        if not d2[best] < max_dist * max_dist:
            sdf[i] = np.nan
            closest[i] = np.nan
            face[i] = -1
            feature[i] = -1
            continue
        d = math.sqrt(d2[best])
        sgn = 1.0
        if sign == "winding_number":
            qa, qb, qc = a - p, b - p, c - p
            la = np.linalg.norm(qa, axis=1, keepdims=True)
            lb = np.linalg.norm(qb, axis=1, keepdims=True)
            lc = np.linalg.norm(qc, axis=1, keepdims=True)
            with np.errstate(divide="ignore", invalid="ignore"):
                qa, qb, qc = qa / la, qb / lb, qc / lc
                num = np.einsum("ij,ij->i", qa, np.cross(qb - qa, qc - qa))
                den = 1 + np.einsum("ij,ij->i", qa, qb) + np.einsum("ij,ij->i", qa, qc)
                den = den + np.einsum("ij,ij->i", qb, qc)
                omega = np.nansum(2 * np.arctan2(num, den))
            sgn = -1.0 if omega / (4 * math.pi) > 0.5 else 1.0
        sdf[i] = sgn * d
        closest[i] = cp[best]
        face[i] = best
        feature[i] = feat[best]
    return sdf, closest, face, feature
