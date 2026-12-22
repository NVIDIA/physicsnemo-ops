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
FLARE and FLARE++ attention from the public ops.

Attention through a few learned queries.

A reference implementation to copy into a model. It has no parameters: the
model owns the learned queries and whatever produces the keys and values of
its points. FLARE (Puri et al., arXiv 2508.12594) does two steps, one op each:

1. Pool (``attn_lse_reduce``): the ``S`` queries attend over all the points,
   which gives ``S`` pooled tokens per head.
2. Read back (``attn_apply``): every point attends over the ``S`` queries and
   reads the pooled tokens.

FLARE++ (Puri et al., arXiv 2608.11519) first builds the queries from the
input: learned seeds pool the synthesis keys of the points (which are also
their values), and the result is added, through a learned per-head gate, to the
normalized fixed queries. The pool and read-back steps then run with these
queries. The cost is linear in the number of points in both cases.
"""

from __future__ import annotations

from typing import Literal

import jax.numpy as jnp
from jaxtyping import Float

import jax
from physicsnemo_ops._core.precision import PrecisionName
from physicsnemo_ops.jax.layer_norm import layer_norm, rms_norm

from . import attn_apply, attn_lse_reduce

NormName = Literal["rms", "layer"]
_DEFAULT_EPS = {"rms": 1e-6, "layer": 1e-5}


def flare_attention(
    queries: Float[jax.Array, "batch_or_1 heads n_queries dim_head"],
    keys: Float[jax.Array, "batch n_points heads dim_head"],
    values: Float[jax.Array, "batch n_points heads dim_head"],
    *,
    scale: float | None = None,
    precision: PrecisionName | None = None,
    seeds: Float[jax.Array, "batch_or_1 heads n_queries dim_head"] | None = None,
    synth_keys: Float[jax.Array, "batch n_points heads dim_head"] | None = None,
    gate_logit: Float[jax.Array, " heads"] | None = None,
    norm: NormName | None = None,
    key_norm_weight: Float[jax.Array, " dim_head"] | None = None,
    key_norm_bias: Float[jax.Array, " dim_head"] | None = None,
    seed_norm_weight: Float[jax.Array, " dim_head"] | None = None,
    seed_norm_bias: Float[jax.Array, " dim_head"] | None = None,
    norm_eps: float | None = None,
) -> Float[jax.Array, "batch n_points heads dim_head"]:
    """
    Pool the points into the queries, then let every point read them back.

    Without ``seeds``, ``synth_keys`` and ``gate_logit`` this is FLARE; with all
    three it is FLARE++, whose queries are synthesized from the input.

    Parameters
    ----------
    queries : Float[jax.Array, "batch_or_1 heads n_queries dim_head"]
        Learned queries (FLARE++: the fixed anchor queries); a leading 1 is
        shared by the batch.
    keys : Float[jax.Array, "batch n_points heads dim_head"]
        Keys of the points.
    values : Float[jax.Array, "batch n_points heads dim_head"]
        Values of the points.
    scale : float or None, optional
        Attention scale of every step; None is ``1 / sqrt(dim_head)``.
    precision : {"ieee", "tf32x3", "tf32"} or None, optional
        Float32 matmul precision of the ops; None takes their default.
    seeds : Float[jax.Array, "batch_or_1 heads n_queries dim_head"] or None, optional
        FLARE++ learned seeds that pool the synthesis keys.
    synth_keys : Float[jax.Array, "batch n_points heads dim_head"] or None, optional
        FLARE++ synthesis keys of the points, also used as the synthesis values.
    gate_logit : Float[jax.Array, " heads"] or None, optional
        FLARE++ per-head gate logit; the synthesized queries are scaled by
        ``sigmoid(gate_logit)``.
    norm : {"rms", "layer"} or None, optional
        Per-head normalization over ``dim_head`` of the keys, the queries and
        (FLARE++) the seeds and synthesis keys. None normalizes nothing.
    key_norm_weight, key_norm_bias : Float[jax.Array, " dim_head"] or None, optional
        Learned scale (and, for ``norm="layer"``, shift) of the key norm.
        None is no scale (no shift).
    seed_norm_weight, seed_norm_bias : Float[jax.Array, " dim_head"] or None, optional
        The same for the seed norm.
    norm_eps : float or None, optional
        Epsilon of every norm; None is 1e-6 for ``"rms"`` and 1e-5 for
        ``"layer"``.

    Returns
    -------
    Float[jax.Array, "batch n_points heads dim_head"]
        Attended point features.

    Notes
    -----
    With ``norm`` set, FLARE++ computes (per head, ``Na`` a norm with its
    learned parameters and ``N0`` one without)::

        Qd = SDPA(Na(seeds), N0(synth_keys), N0(synth_keys))
        Q  = N0(queries) + sigmoid(gate_logit) * Qd        # in float32
        Z  = SDPA(Q, Na(keys), values)
        Y  = SDPA(Na(keys), Q, Z)

    FLARE with ``norm`` set uses ``N0(queries)`` and ``Na(keys)`` the same way.
    The query terms (the queries' and seeds' norms and the gated sum) are formed
    in float32 (or the wider dtype of ``keys``) and cast to the dtype of
    ``keys``; ``Qd`` itself comes out of the attention in the dtype of ``keys``.
    """
    _check(
        queries,
        keys,
        values,
        seeds,
        synth_keys,
        gate_logit,
        norm,
        key_norm_weight,
        key_norm_bias,
        seed_norm_weight,
        seed_norm_bias,
    )
    eps = _DEFAULT_EPS[norm] if norm is not None and norm_eps is None else norm_eps
    batch = keys.shape[0]
    acc = jnp.promote_types(keys.dtype, jnp.float32)  # query terms: float32 or wider

    if norm is not None:
        queries = _norm(queries.astype(acc), norm, None, None, eps)
        keys = _norm(keys, norm, key_norm_weight, key_norm_bias, eps)

    if seeds is not None and synth_keys is not None and gate_logit is not None:  # FLARE++
        if norm is not None:
            seeds = _norm(seeds.astype(acc), norm, seed_norm_weight, seed_norm_bias, eps)
            synth_keys = _norm(synth_keys, norm, None, None, eps)
        seeds = jnp.broadcast_to(seeds.astype(keys.dtype), (batch, *seeds.shape[1:]))
        synth = synth_keys.transpose(0, 2, 1, 3)
        # 0. Synthesize: the seeds attend over the points; keys are the values.
        dynamic = attn_lse_reduce(seeds, synth, synth, scale=scale, precision=precision)
        gate = jax.nn.sigmoid(gate_logit.astype(acc)).reshape(1, -1, 1, 1)
        queries = queries.astype(acc) + gate * dynamic.astype(acc)

    queries = jnp.broadcast_to(queries.astype(keys.dtype), (batch, *queries.shape[1:]))

    # 1. Pool: the queries attend over the points.
    pooled = attn_lse_reduce(
        queries,
        keys.transpose(0, 2, 1, 3),
        values.transpose(0, 2, 1, 3),
        scale=scale,
        precision=precision,
    )  # (batch, heads, n_queries, dim_head)

    # 2. Read back: every point attends over the queries.
    out: jax.Array = attn_apply(keys, queries, pooled, scale=scale, precision=precision)
    return out


def _norm(x, norm, weight, bias, eps):
    """
    Apply per-head normalization over the last axis; parameters follow ``x``'s dtype.

    Parameters
    ----------
    x : jax.Array
        Input array.
    norm : {"rms", "layer"}
        Normalization kind.
    weight : jax.Array or None
        Optional scale parameter of shape ``(dim_head,)``.
    bias : jax.Array or None
        Optional shift parameter of shape ``(dim_head,)`` (layer norm only).
    eps : float
        Numerical stability epsilon.

    Returns
    -------
    jax.Array
        Normalized array with the shape and dtype of ``x``.
    """
    weight = None if weight is None else weight.astype(x.dtype)
    if norm == "rms":
        return rms_norm(x, weight, eps=eps)
    bias = None if bias is None else bias.astype(x.dtype)
    return layer_norm(x, weight, bias, eps=eps)


def _check(
    queries, keys, values, seeds, synth_keys, gate_logit, norm, key_w, key_b, seed_w, seed_b
) -> None:
    """
    Validate the optional FLARE++ and normalization arguments.

    Parameters
    ----------
    queries, keys, values : jax.Array
        Core FLARE attention operands.
    seeds, synth_keys, gate_logit : jax.Array or None
        Optional FLARE++ synthesis operands (must be supplied all together or none).
    norm : {"rms", "layer"} or None
        Optional per-head normalization kind.
    key_w, key_b, seed_w, seed_b : jax.Array or None
        Optional learned norm scale and shift parameters.
    """
    plus_args = (seeds, synth_keys, gate_logit)
    plus = all(a is not None for a in plus_args)
    if not plus and any(a is not None for a in plus_args):
        raise ValueError("FLARE++ needs all of seeds, synth_keys and gate_logit")
    if norm not in (None, "rms", "layer"):
        raise ValueError(f"norm must be 'rms', 'layer' or None, got {norm!r}")
    if norm is None and any(t is not None for t in (key_w, key_b, seed_w, seed_b)):
        raise ValueError("norm weights and biases need norm='rms' or 'layer'")
    if norm == "rms" and (key_b is not None or seed_b is not None):
        raise ValueError("norm='rms' has no bias")
    if not plus and (seed_w is not None or seed_b is not None):
        raise ValueError("seed norm parameters need FLARE++ seeds")
    heads, dim = keys.shape[2], keys.shape[3]
    for name, t in (("queries", queries), ("seeds", seeds)):
        if t is not None and (t.ndim != 4 or t.shape[1] != heads or t.shape[3] != dim):
            raise ValueError(f"{name} must be (B or 1, {heads}, S, {dim}), got {tuple(t.shape)}")
    if seeds is not None and seeds.shape[2] != queries.shape[2]:
        raise ValueError("seeds and queries must have the same number of queries")
    if synth_keys is not None and synth_keys.shape != keys.shape:
        raise ValueError("synth_keys must have the shape of keys")
    if gate_logit is not None and gate_logit.shape != (heads,):
        raise ValueError(f"gate_logit must have shape ({heads},), got {tuple(gate_logit.shape)}")
    for name, t in (
        ("key_norm_weight", key_w),
        ("key_norm_bias", key_b),
        ("seed_norm_weight", seed_w),
        ("seed_norm_bias", seed_b),
    ):
        if t is not None and t.shape != (dim,):
            raise ValueError(f"{name} must have shape ({dim},), got {tuple(t.shape)}")
