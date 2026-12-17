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
Triton grid-accelerated SDF query for triangle meshes on CUDA (float32).

Builds a fixed-size ``(G, G, G)`` uniform grid over triangle centroids using
plain sync-free torch ops (no ``.tolist()``, no ``torch.nonzero``, no
``torch.unique``), then visits cells ring-by-ring per query in Triton with
exact early termination using ``max_tri_radius``.
"""

from __future__ import annotations

import math

import triton
import triton.language as tl

import torch
from physicsnemo_ops.ops.sdf import (
    FEATURE_EDGE0,
    FEATURE_FACE,
    FEATURE_MISS,
    FEATURE_VERTEX0,
    SIGN_MODES,
)

from .. import _sdf_native

_F_FACE = tl.constexpr(FEATURE_FACE)
_F_EDGE0 = tl.constexpr(FEATURE_EDGE0)
_F_EDGE1 = tl.constexpr(FEATURE_EDGE0 + 1)
_F_EDGE2 = tl.constexpr(FEATURE_EDGE0 + 2)
_F_VERTEX0 = tl.constexpr(FEATURE_VERTEX0)
_F_VERTEX1 = tl.constexpr(FEATURE_VERTEX0 + 1)
_F_VERTEX2 = tl.constexpr(FEATURE_VERTEX0 + 2)
_F_MISS = tl.constexpr(FEATURE_MISS)

FEATURE_EDGE1 = FEATURE_EDGE0 + 1
FEATURE_EDGE2 = FEATURE_EDGE0 + 2
FEATURE_VERTEX1 = FEATURE_VERTEX0 + 1
FEATURE_VERTEX2 = FEATURE_VERTEX0 + 2

_SIGN_NONE = SIGN_MODES["none"]
_SIGN_PSEUDO_NORMAL = SIGN_MODES["pseudo_normal"]

# Largest face index sentinel (matches _NO_INDEX in knn.py).
_NO_FACE = tl.constexpr(0x7FFFFFFF)


@triton.jit
def _closest_point_on_triangle(
    px,
    py,
    pz,
    ax,
    ay,
    az,
    bx,
    by,
    bz,
    cx,
    cy,
    cz,
):
    """
    Compute the exact closest point on triangle ``(a, b, c)`` to ``p``.

    Parameters
    ----------
    px, py, pz : tl.tensor
        Query point coordinates.
    ax, ay, az : tl.tensor
        Triangle vertex 0 coordinates.
    bx, by, bz : tl.tensor
        Triangle vertex 1 coordinates.
    cx, cy, cz : tl.tensor
        Triangle vertex 2 coordinates.

    Returns
    -------
    tuple
        ``(d2, qx, qy, qz, feat)`` squared distance, closest point, and
        feature code (``0..6``).
    """
    abx, aby, abz = bx - ax, by - ay, bz - az
    acx, acy, acz = cx - ax, cy - ay, cz - az
    apx, apy, apz = px - ax, py - ay, pz - az

    d1 = abx * apx + aby * apy + abz * apz
    d2 = acx * apx + acy * apy + acz * apz

    # Default: vertex 0 (region A)
    qx, qy, qz = ax, ay, az
    feat = tl.full((), _F_VERTEX0, tl.int32)
    done = (d1 <= 0.0) & (d2 <= 0.0)

    # Vertex 1 (region B)
    bpx, bpy, bpz = px - bx, py - by, pz - bz
    d3 = abx * bpx + aby * bpy + abz * bpz
    d4 = acx * bpx + acy * bpy + acz * bpz
    is_b = (~done) & (d3 >= 0.0) & (d4 <= d3)
    qx = tl.where(is_b, bx, qx)
    qy = tl.where(is_b, by, qy)
    qz = tl.where(is_b, bz, qz)
    feat = tl.where(is_b, _F_VERTEX1, feat)
    done = done | is_b

    # Edge AB (region AB)
    vc = d1 * d4 - d3 * d2
    is_ab = (~done) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    v_ab = tl.div_rn(d1, tl.where(d1 - d3 != 0.0, d1 - d3, 1.0))
    qx = tl.where(is_ab, ax + v_ab * abx, qx)
    qy = tl.where(is_ab, ay + v_ab * aby, qy)
    qz = tl.where(is_ab, az + v_ab * abz, qz)
    feat = tl.where(is_ab, _F_EDGE0, feat)
    done = done | is_ab

    # Vertex 2 (region C)
    cpx, cpy, cpz = px - cx, py - cy, pz - cz
    d5 = abx * cpx + aby * cpy + abz * cpz
    d6 = acx * cpx + acy * cpy + acz * cpz
    is_c = (~done) & (d6 >= 0.0) & (d5 <= d6)
    qx = tl.where(is_c, cx, qx)
    qy = tl.where(is_c, cy, qy)
    qz = tl.where(is_c, cz, qz)
    feat = tl.where(is_c, _F_VERTEX2, feat)
    done = done | is_c

    # Edge AC (region AC -> FEATURE_EDGE2: between v2 and v0)
    vb = d5 * d2 - d1 * d6
    is_ac = (~done) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    w_ac = tl.div_rn(d2, tl.where(d2 - d6 != 0.0, d2 - d6, 1.0))
    qx = tl.where(is_ac, ax + w_ac * acx, qx)
    qy = tl.where(is_ac, ay + w_ac * acy, qy)
    qz = tl.where(is_ac, az + w_ac * acz, qz)
    feat = tl.where(is_ac, _F_EDGE2, feat)
    done = done | is_ac

    # Edge BC (region BC -> FEATURE_EDGE1: between v1 and v2)
    va = d3 * d6 - d5 * d4
    is_bc = (~done) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    denom_bc = (d4 - d3) + (d5 - d6)
    w_bc = tl.div_rn(d4 - d3, tl.where(denom_bc != 0.0, denom_bc, 1.0))
    qx = tl.where(is_bc, bx + w_bc * (cx - bx), qx)
    qy = tl.where(is_bc, by + w_bc * (cy - by), qy)
    qz = tl.where(is_bc, bz + w_bc * (cz - bz), qz)
    feat = tl.where(is_bc, _F_EDGE1, feat)
    done = done | is_bc

    # Face interior
    is_face = ~done
    denom_f = va + vb + vc
    safe_denom = tl.where(denom_f != 0.0, denom_f, 1.0)
    vf = tl.div_rn(vb, safe_denom)
    wf = tl.div_rn(vc, safe_denom)
    qx = tl.where(is_face, ax + vf * abx + wf * acx, qx)
    qy = tl.where(is_face, ay + vf * aby + wf * acy, qy)
    qz = tl.where(is_face, az + vf * abz + wf * acz, qz)
    feat = tl.where(is_face, _F_FACE, feat)

    dx, dy, dz = px - qx, py - qy, pz - qz
    d2_out = dx * dx + dy * dy + dz * dz
    return d2_out, qx, qy, qz, feat


@triton.jit
def _sdf_grid_kernel(
    queries_ptr,  # [Q, 3] float32
    tri_a_ptr,  # [F, 3] float32 (sorted by cell)
    tri_b_ptr,  # [F, 3] float32 (sorted by cell)
    tri_c_ptr,  # [F, 3] float32 (sorted by cell)
    tri_orig_ptr,  # [F] int32 original face index
    cell_start_ptr,  # [G^3 + 1] int32
    origin_ptr,  # [3] float32
    cell_size_ptr,  # [3] float32 (cx, cy, cz)
    max_rad_ptr,  # [1] float32
    out_dist_ptr,  # [Q] float32
    out_closest_ptr,  # [Q, 3] float32
    out_face_ptr,  # [Q] int64
    out_feat_ptr,  # [Q] int32
    max_dist,  # float32
    G: tl.constexpr,
):
    """Find the exact closest triangle for query ``program_id(0)``."""
    q = tl.program_id(0).to(tl.int64)
    px = tl.load(queries_ptr + q * 3 + 0)
    py = tl.load(queries_ptr + q * 3 + 1)
    pz = tl.load(queries_ptr + q * 3 + 2)

    ox = tl.load(origin_ptr + 0)
    oy = tl.load(origin_ptr + 1)
    oz = tl.load(origin_ptr + 2)
    sx = tl.load(cell_size_ptr + 0)
    sy = tl.load(cell_size_ptr + 1)
    sz = tl.load(cell_size_ptr + 2)
    s_min = tl.minimum(tl.minimum(sx, sy), sz)
    max_rad = tl.load(max_rad_ptr)

    cx = tl.clamp(tl.floor((px - ox) / sx), 0.0, float(G - 1)).to(tl.int32)
    cy = tl.clamp(tl.floor((py - oy) / sy), 0.0, float(G - 1)).to(tl.int32)
    cz = tl.clamp(tl.floor((pz - oz) / sz), 0.0, float(G - 1)).to(tl.int32)

    best_d2 = float("inf")
    best_qx = float("nan")
    best_qy = float("nan")
    best_qz = float("nan")
    best_face = tl.full((), _NO_FACE, tl.int32)
    best_feat = tl.full((), _F_MISS, tl.int32)
    best_dim = tl.full((), 3, tl.int32)

    # Non-finite queries never hit; skip the ring loop entirely.
    q_finite = (
        (tl.abs(px) < float("inf")) & (tl.abs(py) < float("inf")) & (tl.abs(pz) < float("inf"))
    )
    done = tl.where(q_finite, 0, 1)
    for r in range(0, G):
        if done == 0:
            x0 = tl.maximum(cx - r, 0)
            x1 = tl.minimum(cx + r, G - 1)
            y0 = tl.maximum(cy - r, 0)
            y1 = tl.minimum(cy + r, G - 1)
            z0 = tl.maximum(cz - r, 0)
            z1 = tl.minimum(cz + r, G - 1)

            for ix in range(x0, x1 + 1):
                dx_c = tl.abs(ix - cx)
                for iy in range(y0, y1 + 1):
                    dy_c = tl.abs(iy - cy)
                    for iz in range(z0, z1 + 1):
                        dz_c = tl.abs(iz - cz)
                        if tl.maximum(tl.maximum(dx_c, dy_c), dz_c) == r:
                            cid = (ix * G + iy) * G + iz
                            start = tl.load(cell_start_ptr + cid)
                            end = tl.load(cell_start_ptr + cid + 1)
                            for t in range(start, end):
                                t64 = tl.cast(t, tl.int64)
                                ax = tl.load(tri_a_ptr + t64 * 3 + 0)
                                ay = tl.load(tri_a_ptr + t64 * 3 + 1)
                                az = tl.load(tri_a_ptr + t64 * 3 + 2)
                                bx = tl.load(tri_b_ptr + t64 * 3 + 0)
                                by = tl.load(tri_b_ptr + t64 * 3 + 1)
                                bz = tl.load(tri_b_ptr + t64 * 3 + 2)
                                tcx = tl.load(tri_c_ptr + t64 * 3 + 0)
                                tcy = tl.load(tri_c_ptr + t64 * 3 + 1)
                                tcz = tl.load(tri_c_ptr + t64 * 3 + 2)

                                d2, qx, qy, qz, feat = _closest_point_on_triangle(
                                    px, py, pz, ax, ay, az, bx, by, bz, tcx, tcy, tcz
                                )
                                # For very far finite queries, intermediate dot products
                                # can overflow to inf/NaN; fall back to vertex A with
                                # float32-max d2 so max_dist=inf still hits (matches _sdf_native).
                                valid_d2 = d2 >= 0.0
                                qx = tl.where(valid_d2, qx, ax)
                                qy = tl.where(valid_d2, qy, ay)
                                qz = tl.where(valid_d2, qz, az)
                                feat = tl.where(valid_d2, feat, _F_VERTEX0)
                                d2 = tl.where(
                                    valid_d2,
                                    tl.minimum(d2, 3.4028234e38),
                                    3.4028234e38,
                                )
                                orig_f = tl.load(tri_orig_ptr + t64)
                                feat_dim = tl.where(
                                    feat >= _F_VERTEX0,
                                    0,
                                    tl.where(feat >= _F_EDGE0, 1, 2),
                                )
                                better = (
                                    (d2 < best_d2)
                                    | ((d2 == best_d2) & (feat_dim < best_dim))
                                    | (
                                        (d2 == best_d2)
                                        & (feat_dim == best_dim)
                                        & (orig_f < best_face)
                                    )
                                )
                                best_d2 = tl.where(better, d2, best_d2)
                                best_qx = tl.where(better, qx, best_qx)
                                best_qy = tl.where(better, qy, best_qy)
                                best_qz = tl.where(better, qz, best_qz)
                                best_face = tl.where(better, orig_f, best_face)
                                best_feat = tl.where(better, feat, best_feat)
                                best_dim = tl.where(better, feat_dim, best_dim)

            # Lower bound on distance to any triangle whose centroid is in ring >= r + 1.
            # Distance from query p to the nearest point of any cell in ring >= r + 1 is
            # at least r * s_min (for a query inside the grid) minus max_tri_radius.
            # For a query outside the grid, add its distance to the grid bounding box.
            out_dx = tl.maximum(tl.maximum(ox - px, px - (ox + G * sx)), 0.0)
            out_dy = tl.maximum(tl.maximum(oy - py, py - (oy + G * sy)), 0.0)
            out_dz = tl.maximum(tl.maximum(oz - pz, pz - (oz + G * sz)), 0.0)
            # Overflow-free distance to the grid bounding box for very far queries.
            out_scale = tl.maximum(tl.maximum(out_dx, out_dy), out_dz)
            safe_s = tl.where(out_scale > 0.0, out_scale, 1.0)
            ux = out_dx / safe_s
            uy = out_dy / safe_s
            uz = out_dz / safe_s
            out_dist = out_scale * tl.sqrt(ux * ux + uy * uy + uz * uz)
            # Lower bound: either along the ring axis or from outside-box distance.
            ring_lb = tl.maximum(tl.cast(r, tl.float32) * s_min - max_rad, 0.0)
            box_lb = tl.maximum(out_dist - max_rad, 0.0)
            lb = tl.maximum(ring_lb, box_lb)
            best_d = tl.sqrt(best_d2)
            # Only stop on best_d <= lb when a finite distance has been found.
            if ((best_face != _NO_FACE) & (best_d2 < 3.4028234e38) & (best_d <= lb)) | (
                lb > max_dist
            ):
                done = 1

    # Recompute Euclidean distance from (p - best_q) so overflowed far points
    # report dist = +inf while still hitting under max_dist = inf.
    fdx = px - best_qx
    fdy = py - best_qy
    fdz = pz - best_qz
    dist = tl.sqrt(fdx * fdx + fdy * fdy + fdz * fdz)
    max_d2 = max_dist * max_dist
    hit = q_finite & (best_face != _NO_FACE) & (best_d2 < max_d2)
    tl.store(out_dist_ptr + q, tl.where(hit, dist, float("nan")))
    tl.store(out_closest_ptr + q * 3 + 0, tl.where(hit, best_qx, float("nan")))
    tl.store(out_closest_ptr + q * 3 + 1, tl.where(hit, best_qy, float("nan")))
    tl.store(out_closest_ptr + q * 3 + 2, tl.where(hit, best_qz, float("nan")))
    tl.store(out_face_ptr + q, tl.where(hit, best_face.to(tl.int64), -1))
    tl.store(out_feat_ptr + q, tl.where(hit, best_feat, _F_MISS))


def query(
    points: torch.Tensor,
    vertices: torch.Tensor,
    faces: torch.Tensor,
    max_dist: float,
    sign_mode: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Grid-accelerated Triton SDF query on CUDA (``SIGN_PSEUDO_NORMAL`` or ``SIGN_NONE``).

    Parameters
    ----------
    points : torch.Tensor
        ``[Q, 3]`` float32 CUDA query points.
    vertices : torch.Tensor
        ``[V, 3]`` float32 CUDA mesh vertices.
    faces : torch.Tensor
        ``[F, 3]`` int32 CUDA triangle indices.
    max_dist : float
        Miss radius (``inf`` = unbounded).
    sign_mode : int
        ``SIGN_PSEUDO_NORMAL`` or ``SIGN_NONE``.

    Returns
    -------
    tuple of torch.Tensor
        ``(sdf[Q], closest[Q, 3], face[Q] i64, feature[Q] i32)``.
    """
    q_count = points.shape[0]
    f_count = faces.shape[0]
    device = points.device
    if q_count == 0 or f_count == 0:
        return (
            torch.full((q_count,), math.nan, dtype=torch.float32, device=device),
            torch.full((q_count, 3), math.nan, dtype=torch.float32, device=device),
            torch.full((q_count,), -1, dtype=torch.int64, device=device),
            torch.full((q_count,), FEATURE_MISS, dtype=torch.int32, device=device),
        )

    faces_c = faces.clamp(0, vertices.shape[0] - 1)
    a, b, c, normal, *_ = _sdf_native._triangles(vertices, faces_c)

    # Pick fixed grid resolution G purely from face count (zero host sync).
    g = min(32, max(4, int((f_count / 4.0) ** (1.0 / 3.0))))
    num_cells = g * g * g

    # Compute grid bounds from referenced finite triangle vertices only
    # (unreferenced or non-finite vertices must not perturb the grid; sync-free).
    ref_v = torch.cat((a, b, c), dim=0)
    ref_fin = torch.isfinite(ref_v).all(dim=-1, keepdim=True)
    origin = torch.where(ref_fin, ref_v, float("inf")).amin(dim=0)
    hi = torch.where(ref_fin, ref_v, float("-inf")).amax(dim=0)
    origin = torch.where(torch.isfinite(origin), origin, 0.0)
    hi = torch.where(torch.isfinite(hi), hi, origin)
    extent = (hi - origin).clamp_min(1e-6)
    cell_size = extent / float(g)

    cent = (a + b + c) * (1.0 / 3.0)
    rad = torch.maximum(
        torch.maximum((a - cent).norm(dim=-1), (b - cent).norm(dim=-1)),
        (c - cent).norm(dim=-1),
    )
    max_rad = rad.max().reshape(1)

    ijk = ((cent - origin) / cell_size).floor().to(torch.int64).clamp(0, g - 1)
    cell_id = (ijk[:, 0] * g + ijk[:, 1]) * g + ijk[:, 2]
    order = torch.argsort(cell_id, stable=True)

    counts = torch.zeros(num_cells, dtype=torch.int32, device=device)
    counts.scatter_add_(0, cell_id, torch.ones(f_count, dtype=torch.int32, device=device))
    cell_start = torch.zeros(num_cells + 1, dtype=torch.int32, device=device)
    cell_start[1:] = counts.cumsum(0)

    tri_a = a[order].contiguous()
    tri_b = b[order].contiguous()
    tri_c = c[order].contiguous()
    tri_orig = order.to(torch.int32).contiguous()

    out_dist = torch.empty(q_count, dtype=torch.float32, device=device)
    out_closest = torch.empty((q_count, 3), dtype=torch.float32, device=device)
    out_face = torch.empty(q_count, dtype=torch.int64, device=device)
    out_feat = torch.empty(q_count, dtype=torch.int32, device=device)

    _sdf_grid_kernel[(q_count,)](
        points.contiguous(),
        tri_a,
        tri_b,
        tri_c,
        tri_orig,
        cell_start,
        origin.contiguous(),
        cell_size.contiguous(),
        max_rad.contiguous(),
        out_dist,
        out_closest,
        out_face,
        out_feat,
        float(max_dist),
        G=g,
        enable_fp_fusion=False,
    )

    if sign_mode == _SIGN_NONE:
        return out_dist, out_closest, out_face, out_feat

    # SIGN_PSEUDO_NORMAL: compute Baerentzen-Aanaes pseudo-normals (sync-free)
    # and sign only the Q winning hits.
    vertex_pn, edge_pn = _sdf_native._pseudo_normals(faces_c, vertices.shape[0], a, b, c, normal)
    hit = out_face >= 0
    safe_f = out_face.clamp_min(0)
    hit_faces_v = faces_c[safe_f].long()  # [Q, 3]
    pn = torch.where(
        (out_feat == FEATURE_FACE)[:, None],
        normal[safe_f],
        torch.where(
            (out_feat == FEATURE_EDGE0)[:, None],
            edge_pn[safe_f, 0],
            torch.where(
                (out_feat == FEATURE_EDGE1)[:, None],
                edge_pn[safe_f, 1],
                torch.where(
                    (out_feat == FEATURE_EDGE2)[:, None],
                    edge_pn[safe_f, 2],
                    torch.where(
                        (out_feat == FEATURE_VERTEX0)[:, None],
                        vertex_pn[hit_faces_v[:, 0]],
                        torch.where(
                            (out_feat == FEATURE_VERTEX1)[:, None],
                            vertex_pn[hit_faces_v[:, 1]],
                            vertex_pn[hit_faces_v[:, 2]],
                        ),
                    ),
                ),
            ),
        ),
    )
    diff = points - out_closest
    sgn = torch.where((pn * diff).sum(dim=-1) >= 0.0, 1.0, -1.0).to(torch.float32)
    nan = torch.full((), math.nan, dtype=torch.float32, device=device)
    out_sdf = torch.where(hit, sgn * out_dist, nan)
    return out_sdf, out_closest, out_face, out_feat
