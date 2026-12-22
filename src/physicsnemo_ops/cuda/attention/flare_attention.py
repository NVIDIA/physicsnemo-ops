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

A forward-only reference implementation for CUDA arrays with NumPy-style
methods (CuPy). It has no parameters: the caller owns the learned queries and
whatever produces the keys and values of its points. FLARE (Puri et al., arXiv
2508.12594) does two steps, one op each:

1. Pool (``attn_lse_reduce``): the ``S`` queries attend over all the points,
   which gives ``S`` pooled tokens per head.
2. Read back (``attn_apply``): every point attends over the ``S`` queries and
   reads the pooled tokens.

FLARE++ (Puri et al., arXiv 2608.11519) first builds the queries from the
input: learned seeds pool the synthesis keys of the points (which are also
their values), and the result is added, through a learned per-head gate, to the
normalized fixed queries. The pool and read-back steps then run with these
queries.
"""

from __future__ import annotations

import math
from typing import Any, Literal

from physicsnemo_ops._core.precision import PrecisionName
from physicsnemo_ops.cuda.layer_norm import layer_norm, rms_norm

from . import attn_apply, attn_lse_reduce

NormName = Literal["rms", "layer"]
_DEFAULT_EPS = {"rms": 1e-6, "layer": 1e-5}


def flare_attention(
    queries: Any,
    keys: Any,
    values: Any,
    *,
    scale: float | None = None,
    precision: PrecisionName | None = None,
    seeds: Any = None,
    synth_keys: Any = None,
    gate_logit: Any = None,
    norm: NormName | None = None,
    key_norm_weight: Any = None,
    key_norm_bias: Any = None,
    seed_norm_weight: Any = None,
    seed_norm_bias: Any = None,
    norm_eps: float | None = None,
    stream: int | None = None,
) -> Any:
    """
    Pool the points into the queries, then let every point read them back.

    Without ``seeds``, ``synth_keys`` and ``gate_logit`` this is FLARE; with all
    three it is FLARE++, whose queries are synthesized from the input.

    Parameters
    ----------
    queries : array-like (CUDA)
        Learned queries (FLARE++: the fixed anchor queries), shape
        (B or 1, H, S, D); a leading 1 is shared by the batch.
    keys : array-like (CUDA)
        Keys of the points, shape (B, N, H, D).
    values : array-like (CUDA)
        Values of the points, shape (B, N, H, D).
    scale : float or None, optional
        Attention scale of every step; None is ``1 / sqrt(D)``.
    precision : {"ieee", "tf32x3", "tf32"} or None, optional
        Float32 matmul precision of the ops; None takes their default.
    seeds : array-like (CUDA) or None, optional
        FLARE++ learned seeds that pool the synthesis keys, shape
        (B or 1, H, S, D).
    synth_keys : array-like (CUDA) or None, optional
        FLARE++ synthesis keys of the points, also used as the synthesis
        values, shape (B, N, H, D).
    gate_logit : array-like (CUDA) or None, optional
        FLARE++ per-head gate logit, shape (H,); the synthesized queries are
        scaled by ``sigmoid(gate_logit)``.
    norm : {"rms", "layer"} or None, optional
        Per-head normalization over ``D`` of the keys, the queries and
        (FLARE++) the seeds and synthesis keys. None normalizes nothing.
    key_norm_weight, key_norm_bias : array-like (CUDA) or None, optional
        Learned scale (and, for ``norm="layer"``, shift) of the key norm,
        shape (D,). None is no scale (no shift).
    seed_norm_weight, seed_norm_bias : array-like (CUDA) or None, optional
        The same for the seed norm.
    norm_eps : float or None, optional
        Epsilon of every norm; None is 1e-6 for ``"rms"`` and 1e-5 for
        ``"layer"``.
    stream : int, optional
        Raw cudaStream_t handle. Defaults to the producing provider's
        current stream.

    Returns
    -------
    array-like (CUDA)
        Attended point features, shape (B, N, H, D).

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
    acc = "float64" if str(keys.dtype) == "float64" else "float32"  # query terms: float32 or wider

    if norm is not None:
        queries = _norm(queries.astype(acc), norm, None, None, eps, stream)
        keys = _norm(keys, norm, key_norm_weight, key_norm_bias, eps, stream)

    if seeds is not None and synth_keys is not None and gate_logit is not None:  # FLARE++
        if norm is not None:
            seeds = _norm(seeds.astype(acc), norm, seed_norm_weight, seed_norm_bias, eps, stream)
            synth_keys = _norm(synth_keys, norm, None, None, eps, stream)
        seeds = seeds.astype(keys.dtype)
        if seeds.shape[0] != batch:
            seeds = seeds.repeat(batch, axis=0)
        synth = synth_keys.transpose(0, 2, 1, 3).copy()
        # 0. Synthesize: the seeds attend over the points; keys are the values.
        dynamic: Any = attn_lse_reduce(
            seeds, synth, synth, scale=scale, precision=precision, stream=stream
        )
        gate = 1 / (1 + math.e ** -gate_logit.astype(acc))  # sigmoid, operators only
        queries = queries.astype(acc) + gate.reshape(1, -1, 1, 1) * dynamic.astype(acc)

    queries = queries.astype(keys.dtype)
    if queries.shape[0] != batch:
        queries = queries.repeat(batch, axis=0)

    # 1. Pool: the queries attend over the points (the ops take contiguous arrays).
    pooled = attn_lse_reduce(
        queries,
        keys.transpose(0, 2, 1, 3).copy(),
        values.transpose(0, 2, 1, 3).copy(),
        scale=scale,
        precision=precision,
        stream=stream,
    )  # (B, H, S, D)

    # 2. Read back: every point attends over the queries.
    return attn_apply(keys, queries, pooled, scale=scale, precision=precision, stream=stream)


def _norm(x: Any, norm: str, weight: Any, bias: Any, eps: float | None, stream: int | None) -> Any:
    """
    Apply per-head normalization over the last axis; parameters follow ``x``'s dtype.

    Parameters
    ----------
    x : Any
        Input CUDA array.
    norm : {"rms", "layer"}
        Normalization kind.
    weight : Any
        Optional scale parameter of shape ``(dim_head,)``.
    bias : Any
        Optional shift parameter of shape ``(dim_head,)`` (layer norm only).
    eps : float or None
        Numerical stability epsilon (None uses the norm's default).
    stream : int or None
        CUDA stream handle.

    Returns
    -------
    Any
        Normalized array with the shape and dtype of ``x``.
    """
    weight = None if weight is None else weight.astype(x.dtype)
    e = _DEFAULT_EPS[norm] if eps is None else eps
    if norm == "rms":
        return rms_norm(x, weight, eps=e, stream=stream)
    bias = None if bias is None else bias.astype(x.dtype)
    return layer_norm(x, weight, bias, eps=e, stream=stream)


def _check(
    queries: Any,
    keys: Any,
    values: Any,
    seeds: Any,
    synth_keys: Any,
    gate_logit: Any,
    norm: str | None,
    key_w: Any,
    key_b: Any,
    seed_w: Any,
    seed_b: Any,
) -> None:
    """
    Validate the optional FLARE++ and normalization arguments.

    Parameters
    ----------
    queries, keys, values : Any
        Core FLARE attention operands.
    seeds, synth_keys, gate_logit : Any
        Optional FLARE++ synthesis operands (must be supplied all together or none).
    norm : {"rms", "layer"} or None
        Optional per-head normalization kind.
    key_w, key_b, seed_w, seed_b : Any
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
