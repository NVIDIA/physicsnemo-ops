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

"""
JAX frontend for signed distance to a triangle mesh (build once, query many).

The structure is the same ``SdfStructure`` NamedTuple as the other frontends
(a pytree of arrays). ``sdf_query`` is differentiable w.r.t. the points
through ``jax.custom_vjp`` with the analytic gradient of the torch frontend.
On non-CUDA backends both functions lower to a brute-force jnp
implementation with the same sign rules as the torch one; the structure
then carries the mesh and its ``flags`` and no backend data.
"""

from __future__ import annotations

import math
from functools import partial
from typing import Any

import jax.numpy as jnp
import numpy as np
from jaxtyping import Float, Int

import jax
from physicsnemo_ops._core.array import CPU_DEVICE, ArraySpec
from physicsnemo_ops.ops.sdf import (
    DEFAULT_ACCURACY,
    DEFAULT_THRESHOLD,
    DEGENERATE_REL_HEIGHT,
    FEATURE_EDGE0,
    FEATURE_FACE,
    FEATURE_VERTEX0,
    SDF_BUILD,
    SDF_QUERY,
    SIGN_MODES,
    SIGNED_DISTANCE_FIELD,
    SdfStructure,
    describe_structure,
    field_dtype,
    sign_mode_code,
)

from ._dispatch import use_cuda_path
from ._spec import _DTYPES, dtype_code, spec

_JNP_DTYPE = {code: dtype for dtype, code in _DTYPES.items()}

# Feature codes of a triangle's edges and corners.
_EDGE_AB, _EDGE_BC, _EDGE_CA = FEATURE_EDGE0, FEATURE_EDGE0 + 1, FEATURE_EDGE0 + 2
_VERTEX_A, _VERTEX_B, _VERTEX_C = FEATURE_VERTEX0, FEATURE_VERTEX0 + 1, FEATURE_VERTEX0 + 2


def _placed_spec(array: Any, cuda: bool) -> ArraySpec:
    """
    Describe an array together with the route that serves it.

    Parameters
    ----------
    array : jax.Array
        Any array or tracer.
    cuda : bool
        Whether the backend's CUDA path serves the call.

    Returns
    -------
    ArraySpec
        ``spec(array)``. Off the backend's CUDA path the array is described as
        host memory: placement is not visible on tracers, and the jnp
        implementation has no device-specific dtype limits.
    """
    described = spec(array)
    if cuda:
        return described
    return ArraySpec(described.shape, described.dtype, None, CPU_DEVICE)


def _sdf_build_ffi(vertices: jax.Array, faces: jax.Array) -> tuple[jax.Array, ...]:
    """
    Invoke the compiled ``pno_sdf_build`` XLA FFI handler.

    Parameters
    ----------
    vertices : jax.Array
        ``[V, 3]`` float32.
    faces : jax.Array
        ``[F, 3]`` int32.

    Returns
    -------
    tuple of jax.Array
        The backend's opaque arrays, then ``flags``.
    """
    from physicsnemo_ops import _C

    code = dtype_code(vertices.dtype)
    layout = SDF_BUILD.abstract_eval(vertices.shape[0], faces.shape[0], code, backend=True)
    workspace_bytes = _C.sdf_build_workspace_size(vertices.shape[0], faces.shape[0])
    out_types = [
        *(jax.ShapeDtypeStruct(shape, _JNP_DTYPE[dt]) for shape, dt in layout),
        jax.ShapeDtypeStruct((max(workspace_bytes, 1),), jnp.uint8),
    ]
    outs = jax.ffi.ffi_call("pno_sdf_build", out_types, vmap_method="sequential")(
        vertices, faces, granularity=np.int64(_C.sdf_default_granularity)
    )
    return tuple(outs[:-1])


def _sdf_query_ffi(
    points: jax.Array,
    structure: SdfStructure,
    max_dist: float,
    sign_mode: int,
    accuracy: float,
    threshold: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """
    Invoke the compiled ``pno_sdf_query`` XLA FFI handler.

    Parameters
    ----------
    points : jax.Array
        ``[Q, 3]`` in the structure's dtype.
    structure : SdfStructure
        A structure the backend built.
    max_dist : float
        Miss radius (``inf`` = unbounded).
    sign_mode : int
        Sign mode code.
    accuracy : float
        Winding-number accuracy.
    threshold : float
        Winding-number inside threshold.

    Returns
    -------
    tuple of jax.Array
        ``(sdf[Q], closest[Q, 3], face[Q] i64, feature[Q] i32)``.
    """
    from physicsnemo_ops import _C

    q = points.shape[0]
    workspace_bytes = _C.sdf_query_workspace_size(q)
    outputs = SDF_QUERY.abstract_eval(tuple(points.shape), dtype_code(points.dtype))
    out_types = (
        *(jax.ShapeDtypeStruct(shape, _JNP_DTYPE[dt]) for shape, dt in outputs),
        jax.ShapeDtypeStruct((max(workspace_bytes, 1),), jnp.uint8),
    )
    sdf, closest, face, feature, _ = jax.ffi.ffi_call(
        "pno_sdf_query", out_types, vmap_method="sequential"
    )(
        points,
        structure.vertices,
        structure.faces,
        *structure.data,
        structure.flags,
        max_dist=np.float32(max_dist if math.isfinite(max_dist) else -1.0),
        sign=np.int64(sign_mode),
        accuracy=np.float32(accuracy),
        threshold=np.float32(threshold),
    )
    return sdf, closest, face, feature


# ------------------------------------------------------------- native path


def _closest_on_segment(p, a, b, edge_code, a_code, b_code):
    """
    Find the closest point to ``p`` on each segment ``a``-``b``.

    Parameters
    ----------
    p : jax.Array
        One query point, shape ``(3,)``.
    a : jax.Array
        Segment starts, shape ``(F, 3)``.
    b : jax.Array
        Segment ends, shape ``(F, 3)``.
    edge_code : int
        Feature code of the segment's interior.
    a_code : int
        Feature code of ``a``.
    b_code : int
        Feature code of ``b``.

    Returns
    -------
    tuple of jax.Array
        ``(point, squared distance, feature)`` per segment.
    """
    ab = b - a
    den = jnp.sum(ab * ab, -1)
    t = jnp.sum((p - a) * ab, -1) / jnp.where(den > 0, den, 1)
    at_a = ~(den > 0) | (t <= 0)
    at_b = ~at_a & (t >= 1)
    point = jnp.where(at_a[:, None], a, jnp.where(at_b[:, None], b, a + ab * t[:, None]))
    feature = jnp.where(at_a, a_code, jnp.where(at_b, b_code, edge_code))
    return point, jnp.sum((p - point) ** 2, -1), feature


def _closest_on_triangles(p: jax.Array, a: jax.Array, b: jax.Array, c: jax.Array, degenerate):
    """
    Find the closest point to ``p`` on every triangle (Ericson's region tests).

    A degenerate triangle is treated as its three edges.

    Parameters
    ----------
    p : jax.Array
        One query point, shape ``(3,)``.
    a : jax.Array
        First corners, shape ``(F, 3)``.
    b : jax.Array
        Second corners, shape ``(F, 3)``.
    c : jax.Array
        Third corners, shape ``(F, 3)``.
    degenerate : jax.Array
        Boolean ``(F,)``: faces that are segments or points.

    Returns
    -------
    tuple of jax.Array
        ``(point, feature)``: the closest point on each triangle, ``(F, 3)``,
        and the code of the feature it lies on (face, edge or vertex).
    """
    ab, ac, ap = b - a, c - a, p - a
    d1 = jnp.sum(ab * ap, -1)
    d2 = jnp.sum(ac * ap, -1)
    bp = p - b
    d3 = jnp.sum(ab * bp, -1)
    d4 = jnp.sum(ac * bp, -1)
    cp = p - c
    d5 = jnp.sum(ab * cp, -1)
    d6 = jnp.sum(ac * cp, -1)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    eps = jnp.finfo(p.dtype).tiny
    v_ab = d1 / jnp.where(d1 - d3 == 0, eps, d1 - d3)
    w_ac = d2 / jnp.where(d2 - d6 == 0, eps, d2 - d6)
    den_bc = (d4 - d3) + (d5 - d6)
    w_bc = (d4 - d3) / jnp.where(den_bc == 0, eps, den_bc)
    sum_v = va + vb + vc
    v_in = jnp.clip(vb / jnp.where(sum_v == 0, eps, sum_v), 0.0, 1.0)
    w_in = jnp.minimum(jnp.maximum(vc / jnp.where(sum_v == 0, eps, sum_v), 0.0), 1.0 - v_in)
    point = a + ab * v_in[:, None] + ac * w_in[:, None]
    feature = jnp.full(a.shape[0], FEATURE_FACE, jnp.int32)
    in_region = jnp.zeros(a.shape[0], bool)
    # Regions in reverse order of the cascade: the last that matches wins.
    for cond, cand, code in (
        ((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), b + (c - b) * w_bc[:, None], _EDGE_BC),
        ((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * w_ac[:, None], _EDGE_CA),
        ((d6 >= 0) & (d5 <= d6), c, _VERTEX_C),
        ((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * v_ab[:, None], _EDGE_AB),
        ((d3 >= 0) & (d4 <= d3), b, _VERTEX_B),
        ((d1 <= 0) & (d2 <= 0), a, _VERTEX_A),
    ):
        point = jnp.where(cond[:, None], cand, point)
        feature = jnp.where(cond, code, feature)
        in_region = in_region | cond
    # A face with no area has no interior: take the closest of its three edges.
    seg_point, seg_d2, seg_feature = _closest_on_segment(p, a, b, _EDGE_AB, _VERTEX_A, _VERTEX_B)
    for other in (
        _closest_on_segment(p, b, c, _EDGE_BC, _VERTEX_B, _VERTEX_C),
        _closest_on_segment(p, c, a, _EDGE_CA, _VERTEX_C, _VERTEX_A),
    ):
        take = other[1] < seg_d2
        seg_point = jnp.where(take[:, None], other[0], seg_point)
        seg_feature = jnp.where(take, other[2], seg_feature)
        seg_d2 = jnp.where(take, other[1], seg_d2)
    fallback = degenerate | (~in_region & ~(sum_v > 0))
    point = jnp.where(fallback[:, None], seg_point, point)
    feature = jnp.where(fallback, seg_feature, feature)
    return point, feature


def _angle(u, w):
    """
    Compute the angle between two sets of vectors.

    Parameters
    ----------
    u : jax.Array
        Vectors, shape ``(F, 3)``.
    w : jax.Array
        Vectors, shape ``(F, 3)``.

    Returns
    -------
    jax.Array
        Angles in radians, shape ``(F,)``; 0 where a vector has no length.
    """
    length = jnp.sqrt(jnp.sum(u * u, -1) * jnp.sum(w * w, -1))
    cos = jnp.where(length > 0, jnp.sum(u * w, -1) / jnp.where(length > 0, length, 1), 1.0)
    return jnp.arccos(jnp.clip(cos, -1.0, 1.0))


def _pseudo_normals(faces, num_vertices, a, b, c, normal):
    """
    Compute the angle-weighted vertex normals and the edge normals of a mesh.

    Parameters
    ----------
    faces : jax.Array
        Vertex indices, shape ``(F, 3)``.
    num_vertices : int
        Number of vertices.
    a : jax.Array
        First corners, shape ``(F, 3)``.
    b : jax.Array
        Second corners, shape ``(F, 3)``.
    c : jax.Array
        Third corners, shape ``(F, 3)``.
    normal : jax.Array
        Unit face normals (0 for degenerate faces), shape ``(F, 3)``.

    Returns
    -------
    tuple of jax.Array
        ``(vertex, edge)``: per-vertex normals ``(V, 3)`` and, per face and
        edge ``k`` (from corner ``k`` to ``k + 1``), the sum of the normals
        of the faces sharing that edge, ``(F, 3, 3)``.
    """
    corners = ((b - a, c - a), (a - b, c - b), (a - c, b - c))
    angles = jnp.stack([_angle(u, w) for u, w in corners], 1)
    weighted = angles[:, :, None] * normal[:, None, :]
    vertex = jax.ops.segment_sum(weighted.reshape(-1, 3), faces.reshape(-1), num_vertices)
    # Undirected edges, sorted so the faces sharing an edge are adjacent.
    lo = jnp.minimum(faces, jnp.roll(faces, -1, 1)).reshape(-1)
    hi = jnp.maximum(faces, jnp.roll(faces, -1, 1)).reshape(-1)
    order = jnp.lexsort((hi, lo))
    first = jnp.concatenate(
        [jnp.array([True]), (lo[order][1:] != lo[order][:-1]) | (hi[order][1:] != hi[order][:-1])]
    )
    edge = jnp.zeros(lo.shape[0], jnp.int32).at[order].set(jnp.cumsum(first) - 1)
    per_edge = jax.ops.segment_sum(jnp.repeat(normal, 3, axis=0), edge, lo.shape[0])
    return vertex, per_edge[edge].reshape(-1, 3, 3)


def _native_query(vertices, faces, points, max_dist, sign_mode, threshold):
    """
    Brute-force jnp query: exact closest point, exact winding-number sign.

    Parameters
    ----------
    vertices : jax.Array
        ``[V, 3]`` vertices.
    faces : jax.Array
        ``[F, 3]`` faces.
    points : jax.Array
        ``[Q, 3]`` query points.
    max_dist : float
        Miss radius (``inf`` = unbounded).
    sign_mode : int
        Sign-mode code (``SIGN_MODES``).
    threshold : float
        Winding-number inside threshold.

    Returns
    -------
    tuple of jax.Array
        ``(sdf[Q], closest[Q, 3], face[Q], feature[Q])`` with the miss sentinels.
    """
    faces = jnp.clip(faces, 0, vertices.shape[0] - 1)  # out of range: clamped
    tri = vertices[faces]
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    cross = jnp.cross(b - a, c - a)
    cross_sq = jnp.sum(cross * cross, -1)
    longest = jnp.max(jnp.sum((tri - jnp.roll(tri, -1, 1)) ** 2, -1), -1)
    degenerate = ~(cross_sq > (DEGENERATE_REL_HEIGHT * longest) ** 2)
    normal = cross / jnp.where(degenerate, 1.0, jnp.sqrt(cross_sq))[:, None]
    normal = jnp.where(degenerate[:, None], 0.0, normal)
    pseudo = sign_mode == SIGN_MODES["pseudo_normal"]
    winding = sign_mode == SIGN_MODES["winding_number"]
    if pseudo:
        vertex_pn, edge_pn = _pseudo_normals(faces, vertices.shape[0], a, b, c, normal)
    max_d2 = max_dist * max_dist
    largest = jnp.finfo(points.dtype).max
    face_dtype = jax.dtypes.canonicalize_dtype(jnp.int64)  # int32 without x64

    def one(p):
        """
        Evaluate a single query point.

        Parameters
        ----------
        p : jax.Array
            ``[3]`` query point.

        Returns
        -------
        tuple of jax.Array
            ``(sdf, closest, face, feature)`` for this point.
        """
        cp, feature = _closest_on_triangles(p, a, b, c, degenerate)
        d2 = jnp.sum((p - cp) ** 2, -1)
        # A squared distance that overflows still hits under max_dist = inf.
        d2 = jnp.where(jnp.isnan(d2), jnp.inf, jnp.minimum(d2, largest))
        dim = jnp.where(feature >= FEATURE_VERTEX0, 0, jnp.where(feature >= FEATURE_EDGE0, 1, 2))
        best = jnp.lexsort((jnp.arange(a.shape[0]), dim, d2))[0]
        diff = p - cp[best]
        sgn = jnp.ones((), points.dtype)
        if pseudo:
            code = feature[best]
            on_edge = edge_pn[best, jnp.clip(code - FEATURE_EDGE0, 0, 2)]
            on_vertex = vertex_pn[faces[best, jnp.clip(code - FEATURE_VERTEX0, 0, 2)]]
            pn = jnp.where(
                code == FEATURE_FACE,
                normal[best],
                jnp.where(code < FEATURE_VERTEX0, on_edge, on_vertex),
            )
            sgn = jnp.where(jnp.sum(pn * diff) >= 0, 1.0, -1.0).astype(points.dtype)
        elif winding:
            qa, qb, qc = a - p, b - p, c - p
            qa = qa / jnp.linalg.norm(qa, axis=-1, keepdims=True)
            qb = qb / jnp.linalg.norm(qb, axis=-1, keepdims=True)
            qc = qc / jnp.linalg.norm(qc, axis=-1, keepdims=True)
            num = jnp.sum(qa * jnp.cross(qb - qa, qc - qa), -1)
            den = 1 + jnp.sum(qa * qb, -1) + jnp.sum(qa * qc, -1) + jnp.sum(qb * qc, -1)
            angle = jnp.where(degenerate, 0.0, jnp.nan_to_num(2 * jnp.arctan2(num, den)))
            sgn = jnp.where(jnp.sum(angle) > 4 * jnp.pi * threshold, -1.0, 1.0).astype(points.dtype)
        hit = jnp.all(jnp.isfinite(p)) & (d2[best] < max_d2)
        nan = jnp.array(jnp.nan, points.dtype)
        return (
            jnp.where(hit, sgn * jnp.sqrt(jnp.sum(diff * diff)), nan),
            jnp.where(hit, cp[best], nan),
            jnp.where(hit, best.astype(face_dtype), -1),
            jnp.where(hit, feature[best], -1),
        )

    # Chunks of queries bound the [chunk, F] temporaries.
    chunk = max(1, min(points.shape[0], (1 << 22) // max(a.shape[0], 1)))
    return jax.lax.map(one, points, batch_size=chunk)


def _native_flags(vertices: jax.Array, faces: jax.Array) -> jax.Array:
    """
    Count the mesh defects reported in ``flags`` (jnp).

    Parameters
    ----------
    vertices : jax.Array
        ``[V, 3]`` vertices.
    faces : jax.Array
        ``[F, 3]`` int32 faces.

    Returns
    -------
    jax.Array
        ``[4]`` int32: out-of-range face indices, degenerate faces, boundary
        edges, non-manifold edges.
    """
    num_vertices = vertices.shape[0]
    bad = (faces < 0) | (faces >= num_vertices)
    faces = jnp.clip(faces, 0, num_vertices - 1)
    tri = vertices[faces]
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    normal = jnp.cross(b - a, c - a)
    longest = jnp.max(jnp.sum((tri - jnp.roll(tri, -1, 1)) ** 2, -1), -1)
    degenerate = ~(jnp.sum(normal * normal, -1) > (DEGENERATE_REL_HEIGHT * longest) ** 2)
    # Undirected edges, sorted so the faces sharing an edge are adjacent.
    lo = jnp.minimum(faces, jnp.roll(faces, -1, 1)).reshape(-1)
    hi = jnp.maximum(faces, jnp.roll(faces, -1, 1)).reshape(-1)
    order = jnp.lexsort((hi, lo))
    lo, hi = lo[order], hi[order]
    same = (lo[1:] == lo[:-1]) & (hi[1:] == hi[:-1])  # edge i + 1 repeats edge i
    first = jnp.concatenate([jnp.array([True]), ~same])
    last = jnp.concatenate([~same, jnp.array([True])])
    boundary = first & last  # an edge on one face
    non_manifold = first[:-2] & same[:-1] & same[1:]  # an edge on three or more faces
    counters = [jnp.sum(jnp.any(bad, 1)), jnp.sum(degenerate), jnp.sum(boundary)]
    return jnp.stack([*counters, jnp.sum(non_manifold)]).astype(jnp.int32)


# ------------------------------------------------------------- custom vjp


@partial(jax.custom_vjp, nondiff_argnums=(5, 6, 7, 8))
def _sdf_query(points, vertices, faces, flags, data, max_dist, sign_mode, accuracy, threshold):
    """
    Differentiable query primitive (custom_vjp over the query points).

    Parameters
    ----------
    points : jax.Array
        ``[Q, 3]`` query points (the only differentiable input).
    vertices, faces, flags : jax.Array
        The structure's mesh and flags.
    data : tuple of jax.Array
        The structure's opaque arrays (empty for a native-built structure).
    max_dist, sign_mode, accuracy, threshold : float or int
        Static query scalars (non-differentiable).

    Returns
    -------
    tuple of jax.Array
        ``(sdf[Q], closest[Q, 3], face[Q], feature[Q])``.
    """
    # A structure without data is left to the native query, which reads only the mesh.
    if data and use_cuda_path(points, vertices):
        structure = SdfStructure(vertices, faces, flags, data)
        return _sdf_query_ffi(points, structure, max_dist, sign_mode, accuracy, threshold)
    return _native_query(vertices, faces, points, max_dist, sign_mode, threshold)


def _vjp_fwd(points, vertices, faces, flags, data, max_dist, sign_mode, accuracy, threshold):
    """
    Forward rule: run the query and save what the backward needs.

    Parameters
    ----------
    points : jax.Array
        ``[Q, 3]`` query points.
    vertices, faces, flags : jax.Array
        The structure's mesh and flags.
    data : tuple of jax.Array
        The structure's opaque arrays.
    max_dist, sign_mode, accuracy, threshold : float or int
        Static query scalars.

    Returns
    -------
    outputs : tuple of jax.Array
        ``(sdf, closest, face, feature)``.
    residuals : tuple
        ``(points, vertices, faces, outputs)`` for the backward.
    """
    out = _sdf_query(points, vertices, faces, flags, data, max_dist, sign_mode, accuracy, threshold)
    return out, (points, vertices, faces, out)


def _vjp_bwd(max_dist, sign_mode, accuracy, threshold, res, g):
    """
    Backward rule: linearised closest point, gradient w.r.t. points only.

    Parameters
    ----------
    max_dist, sign_mode, accuracy, threshold : float or int
        Static scalars (unused).
    res : tuple
        Residuals saved by ``_vjp_fwd``.
    g : tuple of jax.Array
        Cotangents of ``(sdf, closest, face, feature)``.

    Returns
    -------
    tuple
        Cotangent of ``points`` followed by ``None`` for the structure (its
        three arrays and the ``data`` tuple).
    """
    del max_dist, sign_mode, accuracy, threshold
    points, vertices, faces, (sdf, closest, face, feature) = res
    g_sdf, g_closest, _, _ = g
    hit = feature >= 0
    tri = vertices[faces[jnp.maximum(face, 0)]]
    n = jnp.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    tiny = jnp.finfo(points.dtype).tiny
    n = n / jnp.maximum(jnp.linalg.norm(n, axis=-1, keepdims=True), tiny)
    edge_k = jnp.clip(feature - FEATURE_EDGE0, 0, 2)
    idx = jnp.arange(points.shape[0])
    e = tri[idx, (edge_k + 1) % 3] - tri[idx, edge_k]
    e = e / jnp.maximum(jnp.linalg.norm(e, axis=-1, keepdims=True), tiny)
    eye = jnp.broadcast_to(jnp.eye(3, dtype=points.dtype), (points.shape[0], 3, 3))
    j_face = eye - n[:, :, None] * n[:, None, :]
    j_edge = e[:, :, None] * e[:, None, :]
    is_face = (feature == FEATURE_FACE)[:, None, None]
    is_edge = ((feature >= FEATURE_EDGE0) & (feature < FEATURE_VERTEX0))[:, None, None]
    jac = jnp.where(is_face, j_face, jnp.where(is_edge, j_edge, 0.0))
    jac = jnp.where(hit[:, None, None], jac, 0.0)
    c = jax.lax.stop_gradient(closest) + jnp.einsum(
        "qij,qj->qi", jac, points - jax.lax.stop_gradient(points)
    )
    diff = points - c
    r = jnp.linalg.norm(diff, axis=-1, keepdims=True)
    sgn = jnp.sign(jax.lax.stop_gradient(sdf))[:, None]
    grad = g_sdf[:, None] * sgn * diff / jnp.maximum(r, tiny)
    grad = grad + jnp.einsum("qij,qi->qj", jac, g_closest)
    grad = jnp.where(hit[:, None], grad, 0.0)
    grad = jnp.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
    return (grad, None, None, None, None)


_sdf_query.defvjp(_vjp_fwd, _vjp_bwd)


# ------------------------------------------------------------- public API


def sdf_build(
    vertices: Float[jax.Array, "n_vertices 3"],
    faces: Int[jax.Array, "n_faces 3"],
) -> SdfStructure:
    """
    Build the query structure of a triangle mesh for ``sdf_query``.

    Parameters
    ----------
    vertices : Float[jax.Array, "n_vertices 3"]
        Mesh vertices, float32.
    faces : Int[jax.Array, "n_faces 3"]
        Triangle vertex indices, int32 or int64 (converted to int32).

    Returns
    -------
    SdfStructure
        A pytree of arrays. ``flags`` counts out-of-range indices, degenerate
        faces, boundary edges, non-manifold edges. ``data`` holds the
        backend's arrays: they are opaque, do not index into them. It is empty
        on non-CUDA backends.

    Notes
    -----
    Forward-only. On non-CUDA backends the structure holds the mesh and its
    ``flags`` (out-of-range indices are counted and clamped, never raised);
    queries then run a brute-force reference.
    """
    cuda = use_cuda_path(vertices, faces)
    SDF_BUILD.validate(_placed_spec(vertices, cuda), _placed_spec(faces, cuda), casts=True)
    faces = faces.astype(jnp.int32)  # any index dtype
    if cuda:
        *data, flags = _sdf_build_ffi(vertices, faces)
        return SdfStructure(vertices, faces, flags, tuple(data))
    return SdfStructure(vertices, faces, _native_flags(vertices, faces))


def sdf_query(
    structure: SdfStructure,
    points: Float[jax.Array, "... 3"],
    *,
    max_dist: float = math.inf,
    sign: str = "pseudo_normal",
    accuracy: float = DEFAULT_ACCURACY,
    threshold: float = DEFAULT_THRESHOLD,
    return_feature: bool = False,
) -> tuple[jax.Array, ...]:
    """
    Signed distance from points to the mesh behind ``structure``.

    Parameters
    ----------
    structure : SdfStructure
        Output of ``sdf_build``.
    points : Float[jax.Array, "... 3"]
        Query points, ``[..., 3]``; leading dimensions are kept. Converted to
        the structure's dtype.
    max_dist : float, optional
        Queries with no triangle strictly closer than this miss (``sdf = NaN``,
        ``closest = NaN``, ``face = -1``). ``inf`` never misses. Static under
        jit.
    sign : str, optional
        ``"pseudo_normal"`` (default; exact for watertight, consistently
        oriented meshes), ``"winding_number"`` (robust for open meshes), or
        ``"none"`` (unsigned distance). Static under jit.
    accuracy : float, optional
        Winding-number accuracy; higher is more accurate. Static under jit.
    threshold : float, optional
        Winding number above which a point is inside. Static under jit.
    return_feature : bool, optional
        Also return the closest-feature code (0 face, 1..3 edge, 4..6 vertex,
        -1 miss).

    Returns
    -------
    sdf : Float[jax.Array, "..."]
        Signed distance (negative inside; NaN on a miss).
    closest : Float[jax.Array, "... 3"]
        Closest point on the mesh.
    face : Int[jax.Array, "..."]
        Closest face index, int64 (-1 on a miss).
    feature : Int[jax.Array, "..."]
        Only when ``return_feature``.

    Notes
    -----
    Differentiable w.r.t. ``points`` (analytic vjp, zero on misses and on the
    surface). Reverse mode composes (``grad``, ``jacrev(grad)``); forward
    mode (``jvp``, ``jacfwd``, ``hessian``) is not supported through the
    ``custom_vjp``. Under ``vmap`` the FFI runs once per batch element. On
    the CUDA path ``face`` is int64 even with x64 disabled; the non-CUDA
    fallback follows JAX's default int width and resolves fp32 near-ties on
    its own (distances agree, face ids may differ there).
    """

    def placed(array: Any) -> ArraySpec:
        """
        Describe an array of the call (the structure's type is checked first).

        Parameters
        ----------
        array : jax.Array
            A structure array or the points.

        Returns
        -------
        ArraySpec
            The array, placed on the route that serves this query.
        """
        cuda = bool(structure.data) and use_cuda_path(points, structure.vertices)
        return _placed_spec(array, cuda)

    described = describe_structure(structure, placed)
    vertices, faces, flags, data = structure
    SDF_QUERY.validate(described, placed(points), max_dist, sign, accuracy, threshold, casts=True)
    pts = points.astype(vertices.dtype).reshape(-1, 3)
    flat = _sdf_query(
        pts,
        vertices,
        faces,
        flags,
        data,
        float(max_dist),
        int(sign_mode_code(sign)),
        float(accuracy),
        float(threshold),
    )
    shapes = SDF_QUERY.abstract_eval(tuple(points.shape), described.vertices.dtype)
    out: tuple[Any, ...] = tuple(
        a.reshape(shape) for a, (shape, _) in zip(flat, shapes, strict=True)
    )
    return out if return_feature else out[:3]


def signed_distance_field(
    vertices: Float[jax.Array, "n_vertices 3"],
    faces: Int[jax.Array, ...],
    points: Float[jax.Array, "... 3"],
    *,
    max_dist: float = math.inf,
    sign: str = "pseudo_normal",
    accuracy: float = DEFAULT_ACCURACY,
    threshold: float = DEFAULT_THRESHOLD,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """
    One-shot signed distance field: ``sdf_build`` followed by ``sdf_query``.

    Parameters
    ----------
    vertices : Float[jax.Array, "n_vertices 3"]
        Mesh vertices, ``[V, 3]``, of any float dtype. The field is computed in
        float32 (float64 for float64 vertices in host memory).
    faces : Int[jax.Array, "..."]
        Triangle vertex indices, ``[F, 3]`` or flat ``[3 F]``, int32 or int64.
    points : Float[jax.Array, "... 3"]
        Query points, ``[..., 3]``, of any float dtype; ``sdf`` and ``closest``
        are returned in it.
    max_dist : float, optional
        Queries with no triangle strictly closer than this miss (``sdf = NaN``,
        ``closest = NaN``, ``face = -1``). ``inf`` never misses. Static under
        jit.
    sign : str, optional
        ``"pseudo_normal"`` (default; exact for watertight, consistently
        oriented meshes), ``"winding_number"`` (robust for open meshes), or
        ``"none"`` (unsigned distance). Static under jit.
    accuracy : float, optional
        Winding-number accuracy; higher is more accurate. Static under jit.
    threshold : float, optional
        Winding number above which a point is inside. Static under jit.

    Returns
    -------
    sdf : jax.Array
        Signed distance in ``points.dtype``.
    closest : jax.Array
        Closest point in ``points.dtype``.
    face : jax.Array
        Closest face index (int64 on the CUDA path).
    """
    cuda = use_cuda_path(vertices)
    SIGNED_DISTANCE_FIELD.validate(
        _placed_spec(vertices, cuda),
        _placed_spec(faces, cuda),
        _placed_spec(points, cuda),
        max_dist,
        sign,
        accuracy,
        threshold,
    )
    faces = faces.astype(jnp.int32)  # any index dtype
    if faces.ndim == 1:
        faces = faces.reshape(-1, 3)
    compute = _JNP_DTYPE[field_dtype(_placed_spec(vertices, cuda))]
    structure = sdf_build(vertices.astype(compute), faces)
    sdf, closest, face = sdf_query(
        structure,
        points.astype(compute),
        max_dist=max_dist,
        sign=sign,
        accuracy=accuracy,
        threshold=threshold,
    )
    return sdf.astype(points.dtype), closest.astype(points.dtype), face
