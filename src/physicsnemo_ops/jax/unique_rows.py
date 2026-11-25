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
JAX frontends for ``unique_rows`` / ``lookup_rows``.

``unique_rows`` returns fixed N-row outputs (zero tails) plus an ``n_unique``
scalar, the ``jnp.unique(..., size=N, fill_value=0)`` semantics, so it has
static shapes under ``jit``. ``trim=True`` cuts the outputs to the exact size
outside ``jit``. Integer ops: no vjp.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jaxtyping import Int

import jax
from physicsnemo_ops.ops.unique_rows import LOOKUP_ROWS, UNIQUE_ROWS

from ._dispatch import use_cuda_path
from ._spec import dtype_code, jax_dtype, spec


def unique_rows(
    rows: Int[jax.Array, "n_rows c"],
    index_bound: int,
    *,
    sorted: bool = True,
    return_inverse: bool = False,
    return_counts: bool = False,
    trim: bool = False,
) -> jax.Array | tuple[jax.Array, ...]:
    """
    Deduplicate rows of bounded non-negative integers.

    The outputs keep N rows (static shapes, jit-stable):
    ``unique[:n_unique]`` holds the distinct rows and the tail is zero —
    the ``jnp.unique(rows, axis=0, size=N, fill_value=0)`` convention.
    ``trim=True`` cuts them to the exact size instead; that needs the count
    on the host, so it works only outside ``jit``, ``grad`` and ``vmap``.

    Parameters
    ----------
    rows : Int[jax.Array, "n_rows c"]
        Integer rows, int32/int64, ``C in [1, 8]``, values in
        ``[0, index_bound)`` (checked only under
        ``PHYSICSNEMO_OPS_SYNC_DEBUG=1``).
    index_bound : int
        Exclusive upper bound on row values; ``index_bound**C <= 2**63``.
        Static under jit.
    sorted : bool, optional
        Ascending lexicographic order — ``jnp.unique`` parity and
        cross-call determinism (default). ``False`` leaves the order
        unspecified on CUDA.
    return_inverse : bool, optional
        Also return ``inverse[n_rows]`` (int32) with
        ``unique[inverse[i]] == rows[i]``.
    return_counts : bool, optional
        Also return per-unique-row occurrence counts (int32, valid prefix).
    trim : bool, optional
        Cut ``unique`` and ``counts`` to the ``n_unique`` rows that are valid
        (exact-size outputs, as ``torch.unique(dim=0)`` and ``numpy.unique``
        return). That needs the count on the host, so the call waits for the
        device once and cannot be traced. Default False: fixed ``n_rows`` outputs, no wait.

    Returns
    -------
    jax.Array or tuple of jax.Array
        ``unique``, then ``inverse`` and/or ``counts`` when requested, then
        ``n_unique`` (int32 scalar) unless ``trim``. A lone ``unique`` is
        returned as an array, not a tuple.

    Raises
    ------
    ValueError
        If ``trim=True`` inside ``jit``, ``grad`` or ``vmap``.

    Notes
    -----
    Integer op — no gradients. On non-CUDA backends this lowers to
    ``jnp.unique(..., size=N, fill_value=0)`` (always sorted, same
    valid-prefix shape).
    """
    UNIQUE_ROWS.validate(spec(rows), index_bound)
    if use_cuda_path(rows):
        unique, inverse, counts, n_unique = _unique_ffi(rows, index_bound, sorted)
    else:
        n = rows.shape[0]
        unique, inverse, counts = jnp.unique(
            rows,
            axis=0,
            size=n,
            fill_value=0,
            return_inverse=True,
            return_counts=True,
        )
        inverse = inverse.reshape(n).astype(jnp.int32)
        # size=N padding inflates the last count; recompute the true total.
        n_unique = jnp.sum(counts > 0, dtype=jnp.int32).reshape(1)
        counts = jnp.where(jnp.arange(n) < n_unique[0], counts, 0).astype(jnp.int32)
    n_unique = n_unique.reshape(())
    if trim:
        if isinstance(n_unique, jax.core.Tracer):
            raise ValueError(
                "unique_rows: trim=True needs the unique count on the host, so it cannot "
                "run inside jit, grad or vmap; use trim=False and unique[:n_unique]"
            )
        k = int(n_unique)
        unique, counts = unique[:k], counts[:k]
    outs = [unique]
    if return_inverse:
        outs.append(inverse)
    if return_counts:
        outs.append(counts)
    if not trim:
        outs.append(n_unique)
    return tuple(outs) if len(outs) > 1 else outs[0]


def lookup_rows(
    reference: Int[jax.Array, "n_reference c"],
    queries: Int[jax.Array, "n_queries c"],
    index_bound: int,
    *,
    canonicalize: bool = False,
) -> Int[jax.Array, " n_queries"]:
    """
    Find each query row's index among the reference rows, or -1.

    Dispatches to the backend on CUDA; a ``searchsorted`` composition on
    other backends. ``found = indices >= 0`` gives the membership mask.

    Parameters
    ----------
    reference : Int[jax.Array, "n_reference c"]
        Reference rows, int32/int64, values in ``[0, index_bound)``.
        Duplicate rows: which index wins is unspecified.
    queries : Int[jax.Array, "n_queries c"]
        Query rows, same dtype/width. Values outside ``[0, index_bound)``
        report -1 (not an error).
    index_bound : int
        Exclusive upper bound on row values; ``index_bound**C <= 2**63``.
        Static under jit.
    canonicalize : bool, optional
        Sort each row's values ascending on both sides before matching
        (undirected-edge keys).

    Returns
    -------
    Int[jax.Array, " n_queries"]
        Int32 reference row index per query; -1 = not present.

    Notes
    -----
    Integer op — no gradients.
    """
    LOOKUP_ROWS.validate(spec(reference), spec(queries), index_bound)
    if use_cuda_path(reference, queries):
        return _lookup_ffi(reference, queries, index_bound, canonicalize)
    if reference.shape[0] == 0:
        return jnp.full(queries.shape[0], -1, dtype=jnp.int32)
    ref_keys = _pack_keys(reference, index_bound, canonicalize)
    qry_keys = _pack_keys(queries, index_bound, canonicalize)
    order = jnp.argsort(ref_keys)
    sorted_keys = ref_keys[order]
    pos = jnp.searchsorted(sorted_keys, qry_keys)
    pos = jnp.clip(pos, 0, reference.shape[0] - 1)
    hit = (sorted_keys[pos] == qry_keys) & (qry_keys >= 0)
    return jnp.where(hit, order[pos], -1).astype(jnp.int32)


def _unique_ffi(
    rows: jax.Array, index_bound: int, sorted: bool
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """
    Invoke the compiled ``pno_unique_rows`` XLA FFI handler.

    Parameters
    ----------
    rows : jax.Array
        Integer rows, shape ``(N, C)``.
    index_bound : int
        Exclusive upper bound on row values (static).
    sorted : bool
        Lexicographic output order (static).

    Returns
    -------
    tuple of jax.Array
        ``(unique[N, C], inverse[N] i32, counts[N] i32, n_unique[1] i32)``.
    """
    from physicsnemo_ops import _C

    n, c = rows.shape
    workspace_bytes = _C.unique_rows_workspace_size(n, c, sorted)
    outs = UNIQUE_ROWS.abstract_eval(tuple(rows.shape), dtype_code(rows.dtype))
    out_types = (
        *(jax.ShapeDtypeStruct(shape, jax_dtype(dtype)) for shape, dtype in outs),
        jax.ShapeDtypeStruct((workspace_bytes,), jnp.uint8),
    )
    unique, inverse, counts, n_unique, _ = jax.ffi.ffi_call(
        "pno_unique_rows", out_types, vmap_method="sequential"
    )(rows, index_bound=np.int64(index_bound), sorted=np.int32(sorted))
    return unique, inverse, counts, n_unique


def _lookup_ffi(
    reference: jax.Array, queries: jax.Array, index_bound: int, canonicalize: bool
) -> jax.Array:
    """
    Invoke the compiled ``pno_lookup_rows`` XLA FFI handler.

    Parameters
    ----------
    reference : jax.Array
        Reference rows, shape ``(R, C)``.
    queries : jax.Array
        Query rows, shape ``(M, C)``.
    index_bound : int
        Exclusive upper bound on row values (static).
    canonicalize : bool
        Sort each row's values on both sides before matching (static).

    Returns
    -------
    jax.Array
        Int32 ``indices[M]``: matching reference row index, or -1.
    """
    from physicsnemo_ops import _C

    workspace_bytes = _C.lookup_rows_workspace_size(reference.shape[0])
    shape, dtype = LOOKUP_ROWS.abstract_eval(tuple(queries.shape))
    out_types = (
        jax.ShapeDtypeStruct(shape, jax_dtype(dtype)),
        jax.ShapeDtypeStruct((max(workspace_bytes, 1),), jnp.uint8),
    )
    indices, _ = jax.ffi.ffi_call("pno_lookup_rows", out_types, vmap_method="sequential")(
        reference,
        queries,
        index_bound=np.int64(index_bound),
        canonicalize=np.int32(canonicalize),
    )
    return indices


def _pack_keys(rows: jax.Array, index_bound: int, canonicalize: bool) -> jax.Array:
    """
    Pack rows into int64 keys (row[0] most significant) for the fallback.

    Parameters
    ----------
    rows : jax.Array
        Integer rows, shape ``(N, C)``.
    index_bound : int
        Exclusive upper bound on row values.
    canonicalize : bool
        Sort each row's values ascending first.

    Returns
    -------
    jax.Array
        Integer keys; rows with out-of-range values get key -1.

    Raises
    ------
    ValueError
        If x64 is disabled and the key space exceeds int32 (keys would
        silently wrap).
    """
    if jax.config.jax_enable_x64:
        key_dtype = jnp.int64
    elif index_bound ** rows.shape[1] <= 2**31:
        key_dtype = jnp.int32
    else:
        raise ValueError(
            "lookup_rows: the non-CUDA fallback needs jax_enable_x64 when "
            f"index_bound**C exceeds 2**31 (got {index_bound}**{rows.shape[1]})"
        )
    vals = jnp.sort(rows, axis=1) if canonicalize else rows
    vals = vals.astype(key_dtype)
    ok = jnp.all((vals >= 0) & (vals < index_bound), axis=1)
    key = jnp.zeros(rows.shape[0], dtype=key_dtype)
    for j in range(rows.shape[1]):
        key = key * index_bound + vals[:, j]
    return jnp.where(ok, key, -1)
