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
FLARE attention from the public ops: attention through a few learned queries.

A reference implementation to copy into a model. It has no parameters: the
model owns the learned queries and whatever produces the keys and values of
its points. The function does two steps, one op each:

1. Pool (``attn_lse_reduce``): the ``S`` queries attend over all the points,
   which gives ``S`` pooled tokens per head.
2. Read back (``attn_apply``): every point attends over the ``S`` queries and
   reads the pooled tokens.

The cost is linear in the number of points.
"""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Float

import jax
from physicsnemo_ops._core.precision import PrecisionName

from . import attn_apply, attn_lse_reduce


def flare_attention(
    queries: Float[jax.Array, "batch_or_1 heads n_queries dim_head"],
    keys: Float[jax.Array, "batch n_points heads dim_head"],
    values: Float[jax.Array, "batch n_points heads dim_head"],
    *,
    scale: float | None = None,
    precision: PrecisionName | None = None,
) -> Float[jax.Array, "batch n_points heads dim_head"]:
    """
    Pool the points into the queries, then let every point read them back.

    Parameters
    ----------
    queries : Float[jax.Array, "batch_or_1 heads n_queries dim_head"]
        Learned queries; a leading 1 is shared by the batch.
    keys : Float[jax.Array, "batch n_points heads dim_head"]
        Keys of the points.
    values : Float[jax.Array, "batch n_points heads dim_head"]
        Values of the points.
    scale : float or None, optional
        Attention scale of both steps; None is ``1 / sqrt(dim_head)``.
    precision : {"ieee", "tf32x3", "tf32"} or None, optional
        Float32 matmul precision of the two ops; None takes their default.

    Returns
    -------
    Float[jax.Array, "batch n_points heads dim_head"]
        Attended point features.
    """
    queries = jnp.broadcast_to(queries.astype(keys.dtype), (keys.shape[0], *queries.shape[1:]))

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
