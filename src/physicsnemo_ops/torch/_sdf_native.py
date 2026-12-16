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
Plain-torch signed distance to a triangle mesh (the ``native`` implementation).

A brute-force implementation: every query point is tested against every face
(Ericson's closest point, RTCD 5.1.5), ties go to the lowest-dimensional
feature and then the lowest face id, and the winding number is the exact sum
of every face's solid angle (Van Oosterom-Strackee). The sign uses
Baerentzen-Aanaes pseudo-normals. Time grows as Q * F; memory is bounded by
processing queries in chunks.

The build only counts the mesh defects reported in ``flags``. The query reads
the mesh alone and recomputes the normals it needs on every call.
"""

from __future__ import annotations

import math

import torch
from physicsnemo_ops.ops.sdf import (
    DEGENERATE_REL_HEIGHT,
    FEATURE_EDGE0,
    FEATURE_FACE,
    FEATURE_MISS,
    FEATURE_VERTEX0,
    SIGN_MODES,
)

# (point, face) pairs per chunk (~30 temporaries of 3 floats each).
_PAIRS = 1 << 20


def _dot(u: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """
    Dot product over the last axis.

    Parameters
    ----------
    u, w : torch.Tensor
        ``[..., 3]`` vectors (broadcast).

    Returns
    -------
    torch.Tensor
        ``[...]`` dot products.
    """
    return u[..., 0] * w[..., 0] + u[..., 1] * w[..., 1] + u[..., 2] * w[..., 2]


def _cross(u: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """
    Cross product over the last axis.

    Parameters
    ----------
    u, w : torch.Tensor
        ``[..., 3]`` vectors (broadcast).

    Returns
    -------
    torch.Tensor
        ``[..., 3]`` cross products.
    """
    ux, uy, uz = u.unbind(-1)
    wx, wy, wz = w.unbind(-1)
    return torch.stack([uy * wz - uz * wy, uz * wx - ux * wz, ux * wy - uy * wx], -1)


def _triangles(vertices: torch.Tensor, faces: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """
    Corners, unit normals, areas and degeneracy of every face.

    Parameters
    ----------
    vertices : torch.Tensor
        ``[V, 3]``.
    faces : torch.Tensor
        ``[F, 3]`` int, in range.

    Returns
    -------
    tuple of torch.Tensor
        ``a, b, c`` ``[F, 3]``, ``normal`` ``[F, 3]`` (zero when degenerate),
        ``area`` ``[F]``, ``degenerate`` ``[F]`` bool.
    """
    idx = faces.long()
    a, b, c = vertices[idx[:, 0]], vertices[idx[:, 1]], vertices[idx[:, 2]]
    ab, ac = b - a, c - a
    n2 = _cross(ab, ac)
    n2_len_sq = _dot(n2, n2)
    e2 = torch.maximum(torch.maximum(_dot(ab, ab), _dot(ac, ac)), _dot(c - b, c - b))
    rel = torch.tensor(DEGENERATE_REL_HEIGHT, dtype=vertices.dtype)
    degenerate = ~(n2_len_sq > rel * rel * e2 * e2)
    n2_len = n2_len_sq.sqrt()
    normal = torch.where(degenerate[:, None], 0.0, n2 / n2_len[:, None])
    area = torch.where(degenerate, 0.0, 0.5 * n2_len)
    return a, b, c, normal, area, degenerate


def _corner_angles(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """
    Interior angle at each corner, ``[F, 3]``.

    Parameters
    ----------
    a, b, c : torch.Tensor
        Face corners ``[F, 3]``.

    Returns
    -------
    torch.Tensor
        Angles at ``a``, ``b``, ``c`` (callers zero degenerate faces).
    """

    def ang(u: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """
        Angle between ``u`` and ``w`` (0 when either is zero).

        Parameters
        ----------
        u, w : torch.Tensor
            ``[F, 3]`` edge vectors.

        Returns
        -------
        torch.Tensor
            ``[F]`` angles.
        """
        length = (_dot(u, u) * _dot(w, w)).sqrt()
        cos = torch.where(length > 0, _dot(u, w) / length, 1.0)
        return cos.clamp(-1.0, 1.0).acos()

    return torch.stack([ang(b - a, c - a), ang(a - b, c - b), ang(a - c, b - c)], 1)


def _sum_by_group(values: torch.Tensor, group: torch.Tensor, num_groups: int) -> torch.Tensor:
    """
    Sum the rows of ``values`` that share a group id, in row order.

    Parameters
    ----------
    values : torch.Tensor
        ``[N, ...]`` rows.
    group : torch.Tensor
        ``[N]`` int64 group id of each row, in ``[0, num_groups)``.
    num_groups : int
        Number of groups.

    Returns
    -------
    torch.Tensor
        ``[num_groups, ...]`` sums (0 for empty groups).
    """
    order = torch.argsort(group, stable=True)
    lengths = torch.zeros(num_groups, dtype=torch.long, device=group.device)
    lengths.scatter_add_(0, group, torch.ones_like(group))
    return torch.segment_reduce(values[order], "sum", lengths=lengths, unsafe=True, initial=0)


def _edges(faces: torch.Tensor, num_vertices: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Assign an id to every undirected edge of the mesh.

    Parameters
    ----------
    faces : torch.Tensor
        ``[F, 3]`` int, in range.
    num_vertices : int
        ``V``.

    Returns
    -------
    edge : torch.Tensor
        ``[F, 3]`` int64 edge id of each face's edge ``k`` (between local
        vertices ``k`` and ``k + 1``).
    count : torch.Tensor
        ``[3 * F]`` number of face edges on each edge id (zero for unused
        trailing slots, avoiding ``torch.unique``'s CUDA host sync).
    """
    lo = torch.minimum(faces, faces.roll(-1, 1)).long()
    hi = torch.maximum(faces, faces.roll(-1, 1)).long()
    keys = (lo * num_vertices + hi).reshape(-1)
    m = keys.numel()
    if m == 0:
        empty = keys.new_empty((0,), dtype=torch.long)
        return empty.reshape(faces.shape), empty
    sorted_keys, order = keys.sort()
    is_new = torch.ones(m, dtype=torch.bool, device=keys.device)
    is_new[1:] = sorted_keys[1:] != sorted_keys[:-1]
    sorted_ids = is_new.cumsum(0) - 1
    edge = torch.empty_like(sorted_ids)
    edge.scatter_(0, order, sorted_ids)
    count = torch.zeros(m, dtype=torch.long, device=keys.device)
    count.scatter_add_(0, sorted_ids, torch.ones_like(sorted_ids))
    return edge.reshape(faces.shape), count


def build(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """
    Count the mesh defects reported in ``flags``.

    Parameters
    ----------
    vertices : torch.Tensor
        ``[V, 3]``.
    faces : torch.Tensor
        ``[F, 3]`` int32.

    Returns
    -------
    torch.Tensor
        ``[4]`` int32: out-of-range face indices, degenerate faces, boundary
        edges, non-manifold edges.

    Raises
    ------
    ValueError
        On CPU, if a face index is out of range (on CUDA it is counted in
        ``flags[0]`` and clamped).
    """
    v = vertices.shape[0]
    bad = (faces < 0) | (faces >= v)
    if not faces.is_cuda and bool(bad.any()):
        raise ValueError("sdf_build: face index out of range")
    faces = faces.clamp(0, v - 1)
    *_, degenerate = _triangles(vertices, faces)
    _, count = _edges(faces, v)
    counters = [bad.any(1).sum(), degenerate.sum(), (count == 1).sum(), (count > 2).sum()]
    return torch.stack(counters).int()


def _pseudo_normals(
    faces: torch.Tensor,
    num_vertices: int,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    normal: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Vertex and edge pseudo-normals (Baerentzen-Aanaes; not normalised).

    Parameters
    ----------
    faces : torch.Tensor
        ``[F, 3]`` int, in range.
    num_vertices : int
        ``V``.
    a, b, c : torch.Tensor
        Face corners ``[F, 3]``.
    normal : torch.Tensor
        ``[F, 3]`` unit face normals (zero for degenerate faces).

    Returns
    -------
    vertex : torch.Tensor
        ``[V, 3]`` angle-weighted sum of the normals of the faces at each vertex.
    edge : torch.Tensor
        ``[F, 3, 3]`` sum of the normals of the faces sharing each face edge.
    """
    weighted = _corner_angles(a, b, c)[:, :, None] * normal[:, None, :]  # [F, 3, 3]
    vertex = _sum_by_group(weighted.reshape(-1, 3), faces.reshape(-1).long(), num_vertices)
    edge, count = _edges(faces, num_vertices)
    per_edge = _sum_by_group(normal.repeat_interleave(3, 0), edge.reshape(-1), count.shape[0])
    return vertex, per_edge[edge]


def _closest_on_segment(a, b, p, edge_feature, va_feature, vb_feature):
    """
    Closest point on segment ``ab`` to ``p``, with its feature code.

    Parameters
    ----------
    a, b, p : torch.Tensor
        ``[..., 3]`` segment ends and points (broadcast).
    edge_feature, va_feature, vb_feature : int
        Codes for the segment interior and its two ends.

    Returns
    -------
    point : torch.Tensor
        ``[..., 3]`` closest points.
    d2 : torch.Tensor
        ``[...]`` squared distances.
    feature : torch.Tensor
        ``[...]`` feature codes.
    """
    ab = b - a
    den = _dot(ab, ab)
    t = _dot(p - a, ab) / den
    at_a = ~(den > 0) | (t <= 0)
    at_b = ~at_a & (t >= 1)
    point = torch.where(at_a[..., None], a, torch.where(at_b[..., None], b, a + ab * t[..., None]))
    feature = torch.where(at_a, va_feature, torch.where(at_b, vb_feature, edge_feature))
    diff = p - point
    return point, _dot(diff, diff), feature


def _closest_on_degenerate(a, b, c, p):
    """
    Nearest point over a face's three edges (degenerate-face fallback).

    Parameters
    ----------
    a, b, c, p : torch.Tensor
        ``[..., 3]`` corners and points (broadcast).

    Returns
    -------
    tuple of torch.Tensor
        ``(point, d2, feature)`` as for ``_closest_on_segment``.
    """
    best = _closest_on_segment(a, b, p, 1, 4, 5)
    for seg in (_closest_on_segment(b, c, p, 2, 5, 6), _closest_on_segment(c, a, p, 3, 6, 4)):
        take = seg[1] < best[1]
        best = (
            torch.where(take[..., None], seg[0], best[0]),
            torch.where(take, seg[1], best[1]),
            torch.where(take, seg[2], best[2]),
        )
    return best


def _closest_on_triangle(a, b, c, degenerate, p):
    """
    Compute Ericson's closest point (RTCD 5.1.5) for every (point, face) pair.

    Parameters
    ----------
    a, b, c : torch.Tensor
        Face corners ``[1, F, 3]``.
    degenerate : torch.Tensor
        ``[1, F]`` bool: use the segment fallback.
    p : torch.Tensor
        Points ``[C, 1, 3]``.

    Returns
    -------
    point : torch.Tensor
        ``[C, F, 3]`` closest points.
    feature : torch.Tensor
        ``[C, F]`` int feature codes.
    """
    ab, ac = b - a, c - a
    ap, bp, cp = p - a, p - b, p - c
    d1, d2 = _dot(ab, ap), _dot(ac, ap)
    d3, d4 = _dot(ab, bp), _dot(ac, bp)
    d5, d6 = _dot(ab, cp), _dot(ac, cp)
    vc = (d1 * d4) - (d3 * d2)
    vb = (d5 * d2) - (d1 * d6)
    va = (d3 * d6) - (d5 * d4)
    total = va + vb + vc
    v = (vb / total).clamp(0.0, 1.0)
    w = torch.minimum((vc / total).clamp_min(0.0), 1.0 - v)
    point = a + ab * v[..., None] + ac * w[..., None]
    feature = torch.full_like(d1, FEATURE_FACE, dtype=torch.int32)
    # Regions in reverse order of the cascade: the first that matches wins.
    regions = [
        (
            (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0),
            b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))[..., None],
            2,
        ),
        ((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * (d2 / (d2 - d6))[..., None], 3),
        ((d6 >= 0) & (d5 <= d6), c.expand_as(point), 6),
        ((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * (d1 / (d1 - d3))[..., None], 1),
        ((d3 >= 0) & (d4 <= d3), b.expand_as(point), 5),
        ((d1 <= 0) & (d2 <= 0), a.expand_as(point), 4),
    ]
    in_region = torch.zeros_like(d1, dtype=torch.bool)
    for mask, region_point, code in regions:
        point = torch.where(mask[..., None], region_point, point)
        feature = torch.where(mask, code, feature)
        in_region |= mask
    fallback = degenerate | (~in_region & ~(total > 0))
    seg_point, _, seg_feature = _closest_on_degenerate(a, b, c, p)
    point = torch.where(fallback[..., None], seg_point, point)
    feature = torch.where(fallback, seg_feature, feature)
    return point, feature


def _solid_angle(a, b, c, p):
    """
    Van Oosterom-Strackee solid angle of each face seen from each point.

    Parameters
    ----------
    a, b, c, p : torch.Tensor
        ``[..., 3]`` corners and points (broadcast).

    Returns
    -------
    torch.Tensor
        ``[...]`` solid angles (0 when the point is on a corner or the plane).
    """
    qa, qb, qc = a - p, b - p, c - p
    la, lb, lc = qa.norm(dim=-1), qb.norm(dim=-1), qc.norm(dim=-1)
    zero = (la == 0) | (lb == 0) | (lc == 0)
    qa, qb, qc = qa / la[..., None], qb / lb[..., None], qc / lc[..., None]
    num = _dot(qa, _cross(qb - qa, qc - qa))
    den = 1.0 + _dot(qa, qb) + _dot(qa, qc) + _dot(qb, qc)
    return torch.where(zero | (num == 0), 0.0, 2.0 * torch.atan2(num, den))


_CPU_BVH_MIN_FACES = 4096


def _closest_via_bvh_cpu(
    points: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    degenerate: torch.Tensor,
    max_d2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Find exact closest point, face, and feature on CPU via a vectorized LBVH.

    Preserves the exact lexicographic ``(d2, feature_dim, face_id)`` ordering
    of the brute-force path.

    Parameters
    ----------
    points : torch.Tensor
        ``[Q, 3]`` CPU query points.
    a, b, c : torch.Tensor
        ``[T, 3]`` triangle vertices.
    degenerate : torch.Tensor
        ``[T]`` bool degenerate-triangle mask.
    max_d2 : torch.Tensor
        Scalar squared miss threshold.

    Returns
    -------
    tuple of torch.Tensor
        ``(point[Q, 3], feat[Q] i64, face[Q] i64, hit[Q] bool)``.
    """
    from ._cpu_grid import box_d2, build_lbvh

    q = points.shape[0]
    n_faces = a.shape[0]
    dtype = points.dtype
    point = torch.full((q, 3), math.nan, dtype=dtype)
    feat = torch.full((q,), FEATURE_MISS, dtype=torch.int64)
    face = torch.zeros(q, dtype=torch.int64)
    hit = torch.zeros(q, dtype=torch.bool)
    if q == 0 or n_faces == 0:
        return point, feat, face, hit

    t_lo = torch.minimum(torch.minimum(a, b), c)
    t_hi = torch.maximum(torch.maximum(a, b), c)
    centroids = (a + b + c) / 3.0
    bvh = build_lbvh(t_lo, t_hi, centroids, leaf_size=16)
    ls = bvh.leaf_size
    sa, sb, sc, sdeg = a[bvh.order], b[bvh.order], c[bvh.order], degenerate[bvh.order]
    slot = torch.arange(ls)[None, :]

    q_finite = torch.isfinite(points).all(1)
    q_rows = torch.nonzero(q_finite, as_tuple=False).squeeze(1)
    if q_rows.numel() == 0:
        return point, feat, face, hit

    qf = points[q_rows]
    # Pass 1: beam-width-4 nearest-box descent for a tight upper bound per query.
    nodes = torch.ones((qf.shape[0], 1), dtype=torch.long)
    for _ in range(bvh.depth):
        cand = torch.cat([nodes * 2, nodes * 2 + 1], dim=1)  # (Q, 2*W)
        cd2 = box_d2(qf[:, None, :], bvh.tree_lo[cand], bvh.tree_hi[cand])
        keep_w = min(4, cand.shape[1])
        top_pos = torch.topk(cd2, keep_w, dim=1, largest=False).indices
        nodes = cand.gather(1, top_pos)
    leaf_ids = nodes - bvh.pow2  # (Q, W)
    t_idx = (leaf_ids[:, :, None] * ls + slot[None, :, :]).reshape(qf.shape[0], -1)
    valid = t_idx < n_faces
    t_idx_c = t_idx.clamp(max=n_faces - 1)
    bound = torch.empty(qf.shape[0], dtype=dtype)
    p1_chunk = max(1, _PAIRS // t_idx_c.shape[1])
    for lo_p in range(0, qf.shape[0], p1_chunk):
        hi_p = min(qf.shape[0], lo_p + p1_chunk)
        sl = t_idx_c[lo_p:hi_p]
        cp0, _ = _closest_on_triangle(sa[sl], sb[sl], sc[sl], sdeg[sl], qf[lo_p:hi_p, None, :])
        diff0 = qf[lo_p:hi_p, None, :] - cp0
        d2_0 = _dot(diff0, diff0).clamp(max=torch.finfo(dtype).max)
        d2_0 = torch.where(valid[lo_p:hi_p] & ~d2_0.isnan(), d2_0, math.inf)
        bound[lo_p:hi_p] = torch.minimum(d2_0.amin(dim=1), max_d2)

    # Pass 2: pruned level-by-level traversal in query chunks.
    q_chunk = 512
    leaf_chunk = max(1, _PAIRS // ls)
    eps = 1e-5 if dtype == torch.float32 else 1e-11
    for qs in range(0, qf.shape[0], q_chunk):
        qe = min(qf.shape[0], qs + q_chunk)
        m = qe - qs
        qq = qf[qs:qe]
        b_d2 = bound[qs:qe]
        act_q = torch.arange(m)
        act_n = torch.ones(m, dtype=torch.long)
        for _ in range(bvh.depth):
            c_left = act_n * 2
            c_right = c_left + 1
            cand_q = torch.cat([act_q, act_q])
            cand_n = torch.cat([c_left, c_right])
            bd2 = box_d2(qq[cand_q], bvh.tree_lo[cand_n], bvh.tree_hi[cand_n])
            keep = bd2 <= b_d2[cand_q] * (1.0 + eps) + 1e-12
            act_q = cand_q[keep]
            act_n = cand_n[keep]
            if act_q.numel() == 0:
                break
        if act_q.numel() == 0:
            continue

        # Stream surviving (q, leaf) pairs in bounded chunks so worst-case
        # equidistant queries (e.g. center of a sphere) stay memory-bounded.
        best_d2_m = torch.full((m,), math.inf, dtype=dtype)
        best_dim_m = torch.full((m,), 3, dtype=torch.int64)
        best_fid_m = torch.full((m,), n_faces, dtype=torch.int64)
        best_cp_m = torch.full((m, 3), math.nan, dtype=dtype)
        best_cf_m = torch.full((m,), FEATURE_MISS, dtype=torch.int64)

        for lo_l in range(0, act_q.numel(), leaf_chunk):
            aq = act_q[lo_l : lo_l + leaf_chunk]
            leaves = act_n[lo_l : lo_l + leaf_chunk] - bvh.pow2
            t_idx = leaves[:, None] * ls + slot
            valid = t_idx < n_faces
            t_idx_c = t_idx.clamp(max=n_faces - 1)
            cp, cf = _closest_on_triangle(
                sa[t_idx_c], sb[t_idx_c], sc[t_idx_c], sdeg[t_idx_c], qq[aq][:, None, :]
            )
            diff = qq[aq][:, None, :] - cp
            d2 = _dot(diff, diff).clamp(max=torch.finfo(dtype).max)
            d2 = torch.where(valid & ~d2.isnan(), d2, math.inf)
            fids = bvh.order[t_idx_c]

            dim = torch.where(cf >= FEATURE_VERTEX0, 0, torch.where(cf >= FEATURE_EDGE0, 1, 2))
            cand = d2 == d2.min(1, keepdim=True).values
            dim_c = torch.where(cand, dim, 3)
            cand &= dim_c == dim_c.min(1, keepdim=True).values
            best_col = torch.where(cand, fids, n_faces).argmin(dim=1)
            row_idx = torch.arange(aq.numel())
            l_d2 = d2[row_idx, best_col]
            l_dim = dim[row_idx, best_col]
            l_fid = fids[row_idx, best_col]
            l_cp = cp[row_idx, best_col]
            l_cf = cf[row_idx, best_col].long()

            # Merge chunk winners into per-query running best (d2, dim, face_id).
            q_min_d2 = best_d2_m.clone()
            q_min_d2.scatter_reduce_(0, aq, l_d2, reduce="amin")
            is_min_d2 = l_d2 == q_min_d2[aq]
            improved_d2 = q_min_d2 < best_d2_m
            q_min_dim = torch.where(improved_d2, 3, best_dim_m)
            q_min_dim.scatter_reduce_(0, aq, torch.where(is_min_d2, l_dim, 3), reduce="amin")
            is_min_dim = is_min_d2 & (l_dim == q_min_dim[aq])
            improved_dim = improved_d2 | (q_min_dim < best_dim_m)
            q_min_fid = torch.where(improved_dim, n_faces, best_fid_m)
            q_min_fid.scatter_reduce_(0, aq, torch.where(is_min_dim, l_fid, n_faces), reduce="amin")
            win = is_min_dim & (l_fid == q_min_fid[aq])
            win_q = aq[win]
            best_d2_m[win_q] = l_d2[win]
            best_dim_m[win_q] = l_dim[win]
            best_fid_m[win_q] = l_fid[win]
            best_cp_m[win_q] = l_cp[win]
            best_cf_m[win_q] = l_cf[win]

        g_rows = q_rows[qs:qe]
        point[g_rows] = best_cp_m
        feat[g_rows] = best_cf_m
        face[g_rows] = best_fid_m
        hit[g_rows] = best_d2_m < max_d2

    return point, feat, face, hit


def query(
    points: torch.Tensor,
    vertices: torch.Tensor,
    faces: torch.Tensor,
    max_dist: float,
    sign_mode: int,
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Signed distance, closest point, face and feature of every point.

    Parameters
    ----------
    points : torch.Tensor
        ``[Q, 3]`` in the mesh's dtype.
    vertices, faces : torch.Tensor
        The mesh (``faces`` int32).
    max_dist : float
        Miss radius (``inf`` = unbounded).
    sign_mode : int
        Sign mode code.
    threshold : float
        Winding-number inside threshold.

    Returns
    -------
    tuple of torch.Tensor
        ``(sdf[Q], closest[Q, 3], face[Q] i64, feature[Q] i32)``.
    """
    q = points.shape[0]
    dtype, device = points.dtype, points.device
    faces = faces.clamp(0, vertices.shape[0] - 1)  # out of range: clamped
    a, b, c, normal, _area, degenerate = _triangles(vertices, faces)
    n_faces = faces.shape[0]
    max_d2 = torch.tensor(max_dist, dtype=dtype).square()
    winding = sign_mode == SIGN_MODES["winding_number"]
    face = torch.zeros(q, dtype=torch.int64, device=device)
    point = torch.full((q, 3), math.nan, dtype=dtype, device=device)
    feat = torch.full((q,), FEATURE_MISS, dtype=torch.int64, device=device)
    hit = torch.zeros(q, dtype=torch.bool, device=device)
    omega = torch.zeros(q, dtype=dtype, device=device)
    face_ids = torch.arange(n_faces, device=device)
    if not points.is_cuda and not winding and n_faces > _CPU_BVH_MIN_FACES:
        point, feat, face, hit = _closest_via_bvh_cpu(points, a, b, c, degenerate, max_d2)
    else:
        chunk = max(1, _PAIRS // max(1, n_faces))
        for lo in range(0, q if n_faces else 0, chunk):
            p = points[lo : lo + chunk]
            rows = slice(lo, lo + p.shape[0])
            cp, cf = _closest_on_triangle(
                a[None], b[None], c[None], degenerate[None], p[:, None, :]
            )
            diff = p[:, None, :] - cp
            # A squared distance that overflows still hits under max_dist = inf.
            d2 = _dot(diff, diff).clamp(max=torch.finfo(dtype).max)
            d2 = torch.where(d2.isnan(), math.inf, d2)
            dim = torch.where(cf >= FEATURE_VERTEX0, 0, torch.where(cf >= FEATURE_EDGE0, 1, 2))
            # Lexicographic minimum of (d2, feature dimension, face id).
            cand = d2 == d2.min(1, keepdim=True).values
            dim = torch.where(cand, dim, 3)
            cand &= dim == dim.min(1, keepdim=True).values
            best = torch.where(cand, face_ids, n_faces).min(1).values
            take = best[:, None, None].expand(-1, 1, 3)
            point[rows] = cp.gather(1, take).squeeze(1)
            feat[rows] = cf.gather(1, best[:, None]).squeeze(1).long()
            face[rows] = best
            hit[rows] = torch.isfinite(p).all(1) & (d2.gather(1, best[:, None]).squeeze(1) < max_d2)
            if winding:
                angle = _solid_angle(a[None], b[None], c[None], p[:, None, :])
                omega[rows] = torch.where(degenerate[None], 0.0, angle).sum(1)
    face = torch.where(hit, face, 0)
    diff = points - point
    dist = _dot(diff, diff).sqrt()
    sgn = torch.ones_like(dist)
    if sign_mode == SIGN_MODES["pseudo_normal"]:
        vertex_pn, edge_pn = _pseudo_normals(faces, vertices.shape[0], a, b, c, normal)
        edge_k = (feat - FEATURE_EDGE0).clamp(0, 2)
        vertex = faces[face, (feat - FEATURE_VERTEX0).clamp(0, 2)].long()
        pn = torch.where(
            (feat == FEATURE_FACE)[:, None],
            normal[face],
            torch.where(
                (feat < FEATURE_VERTEX0)[:, None], edge_pn[face, edge_k], vertex_pn[vertex]
            ),
        )
        sgn = torch.where(_dot(pn, diff) >= 0, 1.0, -1.0).to(dtype)
    elif winding:
        sgn = torch.where(omega > 4.0 * math.pi * threshold, -1.0, 1.0).to(dtype)
    nan = torch.full((), math.nan, dtype=dtype, device=device)
    return (
        torch.where(hit, sgn * dist, nan),
        torch.where(hit[:, None], point, nan),
        torch.where(hit, face, -1),
        torch.where(hit, feat, FEATURE_MISS).int(),
    )
