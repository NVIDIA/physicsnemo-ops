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

"""JAX frontend for exact 3D k-nearest-neighbor search (forward-only)."""

from __future__ import annotations

import math

import jax.numpy as jnp
from jaxtyping import Float, Int

import jax
from physicsnemo_ops.ops.knn import KNN, backend_max_k

from ._dispatch import use_cuda_path
from ._spec import jax_dtype, spec


def _knn_ffi(points: jax.Array, queries: jax.Array, k: int) -> tuple[jax.Array, jax.Array]:
    """
    Invoke the compiled ``pno_knn`` XLA FFI handler.

    Parameters
    ----------
    points : jax.Array
        Reference points, shape ``(*batch, N, 3)`` float32.
    queries : jax.Array
        Query points, shape ``(*batch, Q, 3)`` float32.
    k : int
        Neighbor count (static under jit; it sizes the outputs).

    Returns
    -------
    indices : jax.Array
        Int32 ``[*batch, Q, k]`` neighbor indices sorted by distance.
    dists : jax.Array
        Float32 ``[*batch, Q, k]`` squared distances.
    """
    from physicsnemo_ops import _C

    batch_shape = points.shape[:-2]
    n, q = points.shape[-2], queries.shape[-2]
    n_batch = math.prod(batch_shape)
    dim = points.shape[-1]
    # The handler takes [B, N, 3]; fold any leading dims into one and pad D < 3.
    pts = points.reshape(n_batch, n, dim)
    qry = queries.reshape(n_batch, q, dim)
    if dim < 3:
        pad = [(0, 0), (0, 0), (0, 3 - dim)]
        pts = jnp.pad(pts, pad)
        qry = jnp.pad(qry, pad)
    workspace_bytes = _C.knn_workspace_size(n, q, n_batch)
    (flat_shape, indices_dtype), (_, dists_dtype) = KNN.abstract_eval(tuple(qry.shape), k)
    (out_shape, _), _ = KNN.abstract_eval(tuple(queries.shape), k)
    out_types = (
        jax.ShapeDtypeStruct(flat_shape, jax_dtype(indices_dtype)),
        jax.ShapeDtypeStruct(flat_shape, jax_dtype(dists_dtype)),
        jax.ShapeDtypeStruct((max(workspace_bytes, 1),), jnp.uint8),  # scratch
    )
    indices, dists, _ = jax.ffi.ffi_call("pno_knn", out_types, vmap_method="sequential")(pts, qry)
    return indices.reshape(out_shape), dists.reshape(out_shape)


# (query, point) pairs per chunk of the native search: bounds its memory.
_PAIR_BUDGET = 1 << 24


def _knn_native(points: jax.Array, queries: jax.Array, k: int) -> tuple[jax.Array, jax.Array]:
    """
    Chunked brute-force native fallback (any backend).

    Parameters
    ----------
    points : jax.Array
        Reference points, shape ``(*batch, N, 3)``.
    queries : jax.Array
        Query points, shape ``(*batch, Q, 3)``.
    k : int
        Neighbor count.

    Returns
    -------
    indices : jax.Array
        Int32 ``[*batch, Q, k]`` neighbor indices (``-1`` padding when ``N < k``).
    dists : jax.Array
        Float32 ``[*batch, Q, k]`` squared distances (``+inf`` padding).
    """
    *batch, n, dim = points.shape
    q = queries.shape[-2]
    kk = min(k, n)
    clouds = math.prod(batch)  # reshape(-1, ...) cannot infer it when n or q is 0
    pts = points.reshape(clouds, n, dim)
    qry = queries.reshape(clouds, q, dim)

    def one_cloud(cloud):
        """
        Search one cloud, a chunk of queries at a time.

        Parameters
        ----------
        cloud : tuple of jax.Array
            ``(points [N, 3], queries [Q, 3])``.

        Returns
        -------
        tuple of jax.Array
            ``(indices [Q, kk], dists [Q, kk])``.
        """
        p, qs = cloud

        def row(x):
            """
            Find the nearest ``kk`` points of one query.

            Parameters
            ----------
            x : jax.Array
                ``[3]`` query.

            Returns
            -------
            tuple of jax.Array
                ``(indices [kk], dists [kk])``.
            """
            d = p - x
            if d.shape[-1] == 3:
                d2 = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2]
            else:
                d2 = jnp.sum(d * d, axis=-1)
            d2 = jnp.where(jnp.isfinite(d2), d2, jnp.inf)  # a NaN / inf point is no neighbour
            neg_d2, idx = jax.lax.top_k(-d2, kk)  # ties resolve to lowest index
            return jnp.where(jnp.isinf(neg_d2), -1, idx), -neg_d2

        chunk = max(1, _PAIR_BUDGET // max(n, 1))
        parts = [jax.vmap(row)(qs[lo : lo + chunk]) for lo in range(0, q, chunk)]
        return jnp.concatenate([i for i, _ in parts]), jnp.concatenate([d for _, d in parts])

    if kk > 0 and q > 0 and pts.shape[0] > 0:
        # shortcut: Python loops over clouds and query chunks, so the traced
        # graph grows with both; lax.map over either fails to compile on CUDA
        # for some sizes (jax 0.12). Go back to lax.map when that is fixed.
        per_cloud = [one_cloud((pts[b], qry[b])) for b in range(pts.shape[0])]
        idx = jnp.stack([i for i, _ in per_cloud])
        dists = jnp.stack([d for _, d in per_cloud])
    else:
        idx = jnp.zeros((pts.shape[0], q, 0), jnp.int32)
        dists = jnp.zeros((pts.shape[0], q, 0), jnp.float32)
    if kk < k:
        pad = [(0, 0), (0, 0), (0, k - kk)]
        idx = jnp.pad(idx, pad, constant_values=-1)
        dists = jnp.pad(dists, pad, constant_values=jnp.inf)
    return (
        idx.astype(jnp.int32).reshape(*batch, q, k),
        dists.astype(jnp.float32).reshape(*batch, q, k),
    )


def knn(
    points: Float[jax.Array, "*batch n_points 3"],
    queries: Float[jax.Array, "*batch n_queries 3"],
    k: int,
) -> tuple[Int[jax.Array, "*batch n_queries k"], Float[jax.Array, "*batch n_queries k"]]:
    """
    Find the k nearest reference points to every query (exact, 3D float32).

    Indices ascend by distance with ties broken by lowest index
    (deterministic). When ``N < k``, trailing entries are ``-1`` / ``+inf``.
    Leading batch dims (shared by both clouds) are independent clouds;
    indices are local to their cloud.

    Parameters
    ----------
    points : Float[jax.Array, "*batch n_points 3"]
        Reference point cloud(s), float32.
    queries : Float[jax.Array, "*batch n_queries 3"]
        Query point cloud(s), float32, same batch shape.
    k : int
        Neighbor count, ``k >= 1``. Static under jit. The backend serves ``k``
        up to its limit; larger ``k`` runs the jnp fallback.

    Returns
    -------
    indices : Int[jax.Array, "*batch n_queries k"]
        Neighbor indices into the matching ``points`` cloud, sorted
        ascending by distance.
    dists : Float[jax.Array, "*batch n_queries k"]
        SQUARED distances.

    Raises
    ------
    ValueError
        If shapes or ``k``'s range are invalid.
    TypeError
        If ``points`` or ``queries`` is not float32, or ``k`` is not an int.

    Notes
    -----
    Discrete and non-differentiable (forward-only). Without the backend this
    runs a brute-force ``top_k`` search in chunks of queries (O(N*Q) time,
    bounded memory).
    """
    KNN.validate(spec(points), spec(queries), k)
    if use_cuda_path(points, queries) and points.shape[-1] <= 3 and k <= backend_max_k():
        return _knn_ffi(points, queries, k)
    return _knn_native(points, queries, k)
