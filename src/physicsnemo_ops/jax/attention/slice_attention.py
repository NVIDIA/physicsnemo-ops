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
JAX ``slice_attn_softmax_reduce``: slice weights and the per-slice partial sums.

Plain ``jax.numpy`` math, differentiated by JAX; it works under ``jit``,
``grad`` and ``vmap`` on any device.
"""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Float

import jax
from physicsnemo_ops._core.precision import PrecisionName
from physicsnemo_ops.ops.slice_attention import SLICE_ATTN_SOFTMAX_REDUCE

from .._spec import spec
from . import _dot_precision, _resolve


def slice_attn_softmax_reduce(
    logits: Float[jax.Array, "batch n_tokens heads slices"],
    fx: Float[jax.Array, "batch n_tokens heads dim"],
    bias: Float[jax.Array, "heads slices"] | None = None,
    *,
    scale: jax.Array | None = None,
    return_weights: bool = False,
    precision: PrecisionName | None = None,
    allow_tf32: bool | None = None,
) -> tuple[jax.Array, ...]:
    """
    Slice encode from slice logits: weigh every token per slice, sum over tokens.

    ``w = softmax_S(logits * scale + bias)``, ``token_partial = sum_n w * fx``
    and ``norm_partial = sum_n w``. Both sums are UNNORMALIZED: divide them
    to get the slice tokens, ``token_partial / (norm_partial + eps)[..., None]``.
    They are sums over tokens, so the partials of separate sets of tokens
    add up. Use it when the model computes the slice logits itself.

    Parameters
    ----------
    logits : Float[jax.Array, "batch n_tokens heads slices"]
        Slice logits.
    fx : Float[jax.Array, "batch n_tokens heads dim"]
        Features to pool, in the dtype of ``logits``.
    bias : Float[jax.Array, "heads slices"] or None, optional
        Added to the scaled logits.
    scale : jax.Array or None, optional
        Per-head multiplier of the logits, ``H`` elements in any shape.
    return_weights : bool, optional
        Also return the weights ``w`` in the dtype of ``logits``.
    precision : {"ieee", "tf32x3", "tf32"} or None, optional
        Float32 matmul precision; None follows ``PNO_ATTN_ROUTE``, else
        ``"tf32"``.
    allow_tf32 : bool or None, optional
        Alias: True -> ``"tf32"``, False -> ``"ieee"``.

    Returns
    -------
    tuple of jax.Array
        ``(token_partial [B, H, S, D], norm_partial [B, H, S])``, float32
        (float64 for float64 inputs), plus ``w [B, N, H, S]`` when
        ``return_weights``.
    """
    prec = _resolve("slice_attn_softmax_reduce", "slice_reduce", precision, allow_tf32)
    SLICE_ATTN_SOFTMAX_REDUCE.validate(
        spec(logits),
        spec(fx),
        spec(bias) if bias is not None else None,
        spec(scale) if scale is not None else None,
    )
    acc = jnp.float64 if logits.dtype == jnp.float64 else jnp.float32
    z = logits.astype(acc)
    if scale is not None:
        z = z * scale.reshape(1, 1, -1, 1).astype(acc)
    if bias is not None:
        z = z + bias.astype(acc)
    w = jax.nn.softmax(z, axis=-1)
    weights = w.astype(logits.dtype)
    token_partial = jnp.einsum(
        "bnhs,bnhd->bhsd", weights.astype(acc), fx.astype(acc), precision=_dot_precision(prec)
    )
    if return_weights:
        return token_partial, w.sum(1), weights
    return token_partial, w.sum(1)
