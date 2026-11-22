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
JAX ``slice_attn_flash_encode``: the slice encode from the slice projection.

Plain ``jax.numpy`` math, differentiated by JAX; it works under ``jit``,
``grad`` and ``vmap`` on any device.
"""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Float

import jax
from physicsnemo_ops.ops.slice_flash_encode import SLICE_ATTN_FLASH_ENCODE

from .._spec import spec


def slice_attn_flash_encode(
    x_mid: Float[jax.Array, "batch n_tokens heads dim"],
    fx_mid: Float[jax.Array, "batch n_tokens heads dim"],
    w_slice: Float[jax.Array, "slices dim"],
    bias: Float[jax.Array, " slices"],
    inv_tau: jax.Array,
    *,
    high_precision: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """
    Slice encode from the slice projection: the op computes the slice logits too.

    ``logits = (x_mid . w_slice^T + bias) * inv_tau[h]``, then as
    ``slice_attn_softmax_reduce``: ``p = softmax_S(logits)``,
    ``acc = sum_n p * fx_mid`` and ``colsum = sum_n p``. Both sums are
    UNNORMALIZED: divide them to get the slice tokens. Use it when the slice
    logits are one linear projection shared by the heads.

    Parameters
    ----------
    x_mid : Float[jax.Array, "batch n_tokens heads dim"]
        Features that decide each token's slices.
    fx_mid : Float[jax.Array, "batch n_tokens heads dim"]
        Features to pool.
    w_slice : Float[jax.Array, "slices dim"]
        Slice projection weight, shared by the heads.
    bias : Float[jax.Array, " slices"]
        Slice projection bias.
    inv_tau : jax.Array
        Inverse temperature per head, ``H`` elements in any shape.
    high_precision : bool, optional
        Accepted for parity with the torch frontend; no effect here.

    Returns
    -------
    tuple of jax.Array
        ``(acc [B, H, S, D], colsum [B, H, S])``, float32 (float64 for
        float64 ``x_mid``).
    """
    del high_precision
    SLICE_ATTN_FLASH_ENCODE.validate(
        spec(x_mid), spec(fx_mid), spec(w_slice), spec(bias), spec(inv_tau)
    )
    acc = jnp.float64 if x_mid.dtype == jnp.float64 else jnp.float32
    z = jnp.einsum("bnhd,sd->bnhs", x_mid.astype(acc), w_slice.astype(acc)) + bias.astype(acc)
    p = jax.nn.softmax(z * inv_tau.reshape(-1, 1).astype(acc), axis=-1)
    return jnp.einsum("bnhs,bnhd->bhsd", p, fx_mid.astype(acc)), p.sum(1)
