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

"""JAX frontend for capped three-dimensional radius search."""

from __future__ import annotations

from typing import cast

import jax.numpy as jnp
import numpy as np
from jaxtyping import Float, Int

import jax
from physicsnemo_ops import _C
from physicsnemo_ops.ops.radius_search import RADIUS_SEARCH, RADIUS_SEARCH_CSR, sample_mode_code

from ._dispatch import use_cuda_path
from ._spec import jax_dtype, spec


def _validate_and_normalize(
    points: jax.Array,
    queries: jax.Array,
    radius: float,
    max_neighbors: int,
    sample: str,
) -> tuple[jax.Array, jax.Array, bool]:
    """
    Validate against the op definition; normalize to ``[B, N, 3]`` and ``[B, Q, 3]``.

    Parameters
    ----------
    points : jax.Array
        Reference points.
    queries : jax.Array
        Query points.
    radius : float
        Search radius.
    max_neighbors : int
        Output capacity per query.
    sample : str
        Sampling mode.

    Returns
    -------
    points : jax.Array
        Normalized reference points.
    queries : jax.Array
        Normalized query points.
    was_unbatched : bool
        Whether rank-two inputs were supplied.

    Raises
    ------
    TypeError
        If the definition rejects a type.
    ValueError
        If the definition rejects a shape or value.
    """
    RADIUS_SEARCH.validate(spec(points), spec(queries), radius, max_neighbors, sample)
    was_unbatched = points.ndim == 2
    if was_unbatched:
        points = jnp.expand_dims(points, 0)
        queries = jnp.expand_dims(queries, 0)
    return points, queries, was_unbatched


def _radius_search_ffi(
    points: jax.Array,
    queries: jax.Array,
    radius: float,
    max_neighbors: int,
    sample_mode: int,
) -> tuple[jax.Array, jax.Array]:
    """
    Invoke the compiled XLA FFI radius-search handler.

    Parameters
    ----------
    points : jax.Array
        Batched float32 reference points.
    queries : jax.Array
        Batched float32 query points.
    radius : float
        Positive finite search radius.
    max_neighbors : int
        Fixed output capacity per query.
    sample_mode : int
        Sample-mode code (see ``sample_mode_code``).

    Returns
    -------
    indices : jax.Array
        Int32 neighbor indices.
    counts : jax.Array
        Int32 valid-prefix lengths.
    """
    batch_size, _, _ = points.shape
    num_queries = queries.shape[1]
    itemsize = np.dtype(np.int32).itemsize
    workspace_bytes = _C.radius_search_workspace_size(
        int(batch_size), int(points.shape[1]), int(num_queries)
    )
    workspace_words = (workspace_bytes + itemsize - 1) // itemsize
    (indices_shape, indices_dtype), (counts_shape, counts_dtype) = RADIUS_SEARCH.abstract_eval(
        tuple(queries.shape), max_neighbors
    )
    output_types = (
        jax.ShapeDtypeStruct(indices_shape, jax_dtype(indices_dtype)),
        jax.ShapeDtypeStruct(counts_shape, jax_dtype(counts_dtype)),
        jax.ShapeDtypeStruct((workspace_words,), jnp.int32),
    )
    result = jax.ffi.ffi_call(
        "pno_radius_search_fwd",
        output_types,
        vmap_method="sequential",
    )(
        points,
        queries,
        radius=np.float32(radius),
        max_neighbors=np.int64(max_neighbors),
        sample_mode=np.int64(sample_mode),
    )
    indices, counts, _workspace = cast(tuple[jax.Array, jax.Array, jax.Array], result)
    return indices, counts


# (query, point) pairs per chunk of the native search: bounds its memory.
_PAIR_BUDGET = 1 << 24

_SAMPLE_VOLUME = 1
_SEED = 0


def _radius_search_cpu(
    points: jax.Array,
    queries: jax.Array,
    radius: float,
    max_neighbors: int,
    sample_mode: int,
) -> tuple[jax.Array, jax.Array]:
    """
    Run the chunked brute-force native search (any backend).

    A query with at most ``max_neighbors`` hits returns them in index order.
    A saturated query returns a random sample of its hits, drawn without
    replacement from a fixed seed: ``points`` mode draws every hit with the
    same probability; ``volume`` mode weights the draw so the picks spread
    over the ball's volume.

    Parameters
    ----------
    points : jax.Array
        Batched float32 reference points.
    queries : jax.Array
        Batched float32 query points.
    radius : float
        Positive finite search radius.
    max_neighbors : int
        Fixed output capacity per query.
    sample_mode : int
        Sample-mode code (see ``sample_mode_code``).

    Returns
    -------
    indices : jax.Array
        Int32 neighbor indices.
    counts : jax.Array
        Int32 valid-prefix lengths.
    """
    num_points = points.shape[1]
    take = min(num_points, max_neighbors)
    point_ids = jnp.arange(num_points, dtype=jnp.int32)
    r = np.float32(radius)
    radius_sq = r * r  # float32, as every other implementation squares it

    def one_cloud(cloud):
        """
        Search one cloud, a chunk of queries at a time.

        Parameters
        ----------
        cloud : tuple of jax.Array
            ``(points [N, 3], queries [Q, 3], cloud index)``.

        Returns
        -------
        tuple of jax.Array
            ``(indices [Q, take], counts [Q])``.
        """
        p, qs, cloud_index = cloud
        cloud_key = jax.random.fold_in(jax.random.key(_SEED), cloud_index)

        def row(query):
            """
            Find up to ``take`` hits of one query.

            Parameters
            ----------
            query : tuple of jax.Array
                ``(x [3], query index)``.

            Returns
            -------
            tuple of jax.Array
                ``(indices [take], count)``.
            """
            x, query_index = query
            d = p - x
            if d.shape[-1] == 3:
                d2 = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2]
            else:
                d2 = jnp.sum(d * d, axis=-1)
            within = d2 <= radius_sq
            hits = jnp.sum(within)
            # Unsaturated: the smallest hit ids (top_k of the negated ids, misses last).
            neg, _ = jax.lax.top_k(jnp.where(within, -point_ids, -num_points), take)
            # Saturated: the hits with the smallest random keys. Volume mode
            # weights each hit by the hit count of its octant
            # (Efraimidis-Spirakis: key = -log(u) / w).
            u = jax.random.uniform(jax.random.fold_in(cloud_key, query_index), (num_points,))
            key = -jnp.log1p(-u)
            if sample_mode == _SAMPLE_VOLUME:
                dim = d.shape[-1]
                if dim == 3:
                    octant = (d[:, 0] >= 0) * 4 + (d[:, 1] >= 0) * 2 + (d[:, 2] >= 0)
                else:
                    octant = jnp.zeros(num_points, dtype=jnp.int32)
                    for axis in range(min(dim, 3)):
                        octant = octant * 2 + (d[:, axis] >= 0).astype(jnp.int32)
                key = key * jnp.zeros(8).at[octant].add(within)[octant]
            _, picked = jax.lax.top_k(jnp.where(within, -key, -jnp.inf), take)
            ids = jnp.where(hits > max_neighbors, jnp.sort(picked), -neg)
            count = jnp.minimum(hits, max_neighbors).astype(jnp.int32)
            return jnp.where(ids < num_points, ids, 0), count

        q = qs.shape[0]
        return jax.lax.map(
            row,
            (qs, jnp.arange(q)),
            batch_size=max(1, min(q, _PAIR_BUDGET // max(num_points, 1))),
        )

    if take > 0 and queries.shape[1] > 0:
        clouds = jnp.arange(points.shape[0])
        indices, counts = jax.lax.map(one_cloud, (points, queries, clouds))
    else:
        indices = jnp.zeros((*queries.shape[:2], take), jnp.int32)
        counts = jnp.zeros(queries.shape[:2], jnp.int32)
    if take < max_neighbors:
        indices = jnp.pad(
            indices,
            ((0, 0), (0, 0), (0, max_neighbors - take)),
            constant_values=0,
        )
    return indices.astype(jnp.int32), counts


def radius_search(
    points: Float[jax.Array, "*batch n_points 3"],
    queries: Float[jax.Array, "*batch n_queries 3"],
    radius: float,
    max_neighbors: int,
    *,
    sample: str = "points",
) -> tuple[
    Int[jax.Array, "*batch n_queries max_neighbors"],
    Int[jax.Array, "*batch n_queries"],
]:
    """
    Find up to max_neighbors points within radius of every query.

    Parameters
    ----------
    points : Float[jax.Array, "*batch n_points 3"]
        Float32 reference points, unbatched or batched.
    queries : Float[jax.Array, "*batch n_queries 3"]
        Float32 queries with matching batch structure.
    radius : float
        Positive finite radius. Boundary points are included.
    max_neighbors : int
        Positive static output capacity per query.
    sample : str, optional
        How the subset is chosen when more than ``max_neighbors`` qualify:
        ``"points"`` (default) follows the input density, ``"volume"`` spreads
        the picks over the ball's volume.

    Returns
    -------
    indices : Int[jax.Array, "*batch n_queries max_neighbors"]
        Point indices. Only the prefix selected by counts is valid.
    counts : Int[jax.Array, "*batch n_queries"]
        Valid prefix lengths, saturated at max_neighbors.

    Notes
    -----
    radius, max_neighbors and sample are static Python scalars under jit. Neighbor
    order is unspecified; when more than ``max_neighbors`` points qualify, the
    result is a pseudo-random sample of them.
    """
    points, queries, was_unbatched = _validate_and_normalize(
        points, queries, radius, max_neighbors, sample
    )
    if use_cuda_path(points, queries) and points.shape[-1] <= 3:
        dim = points.shape[-1]
        if dim < 3:
            pad = [(0, 0), (0, 0), (0, 3 - dim)]
            points = jnp.pad(points, pad)
            queries = jnp.pad(queries, pad)
        indices, counts = _radius_search_ffi(
            points, queries, radius, max_neighbors, sample_mode_code(sample)
        )
    else:
        indices, counts = _radius_search_cpu(
            points, queries, radius, max_neighbors, sample_mode_code(sample)
        )
    if was_unbatched:
        return indices.squeeze(0), counts.squeeze(0)
    return indices, counts


def radius_search_csr(
    points: Float[jax.Array, "*batch n_points dim"],
    queries: Float[jax.Array, "*batch n_queries dim"],
    radius: float,
) -> tuple[Int[jax.Array, " n_edges"], Int[jax.Array, " n_queries_plus_1"]]:
    """
    Find all points within ``radius`` of every query, returned in CSR layout.

    Parameters
    ----------
    points : Float[jax.Array, "*batch n_points dim"]
        Reference point cloud, float32, shape ``(N, D)`` or ``(B, N, D)``.
    queries : Float[jax.Array, "*batch n_queries dim"]
        Query point cloud, float32, matching batch structure.
    radius : float
        Positive finite radius. Boundary points are included.

    Returns
    -------
    indices : Int[jax.Array, " n_edges"]
        Int32 flat point indices ``b * N + p`` for every hit.
    offsets : Int[jax.Array, " n_queries_plus_1"]
        Int32 monotone CSR offsets of length ``B * Q + 1`` (``Q + 1`` when
        unbatched).

    Notes
    -----
    The output length ``E`` is data-dependent, so this function cannot be
    traced under ``jax.jit``. For a JIT-compatible fixed-capacity search, use
    :func:`radius_search`.
    """
    RADIUS_SEARCH_CSR.validate(spec(points), spec(queries), radius)
    if points.ndim == 2:
        pts, qry = points[None], queries[None]
    else:
        pts, qry = points, queries
    batch, n, num_queries = pts.shape[0], pts.shape[1], qry.shape[1]
    if batch == 0 or n == 0 or num_queries == 0:
        return (
            jnp.empty((0,), dtype=jnp.int32),
            jnp.zeros((batch * num_queries + 1,), dtype=jnp.int32),
        )

    radius_sq = jnp.float32(radius) ** jnp.float32(2)
    chunk = max(1, (1 << 24) // n)
    count_parts: list[jax.Array] = []
    index_parts: list[jax.Array] = []
    for b in range(batch):
        p = pts[b]
        for start in range(0, num_queries, chunk):
            q_chunk = qry[b, start : start + chunk]
            diff = p[None, :, :] - q_chunk[:, None, :]
            d2 = diff[..., 0] * diff[..., 0]
            for axis in range(1, p.shape[1]):
                d2 = d2 + diff[..., axis] * diff[..., axis]
            hits = d2 <= radius_sq  # NaN never hits
            count_parts.append(jnp.sum(hits, axis=1, dtype=jnp.int32))
            _, cols = jnp.nonzero(hits)
            cols = cols.astype(jnp.int32)
            if b > 0:
                cols = cols + jnp.int32(b * n)
            index_parts.append(cols)
    counts = jnp.concatenate(count_parts)
    offsets = jnp.concatenate(
        [jnp.zeros((1,), dtype=jnp.int32), jnp.cumsum(counts, dtype=jnp.int32)]
    )
    indices = jnp.concatenate(index_parts)
    return indices, offsets
