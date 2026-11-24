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
Slice attention, the core of physics attention (Transolver), from the public ops.

A reference implementation to copy into a model. It has no parameters: the
model owns the slice projection, the temperatures and the projection to
queries, keys and values, and passes point features it has already projected
per head. The function does three steps, one op each:

1. Slice (``slice_attn_flash_encode``): every point is softly assigned to
   ``S`` slices, and the points of each slice are pooled into one slice token.
2. Attend (``attn_sdpa``): ordinary attention among the ``S`` slice tokens.
3. Deslice (``attn_apply``): every point reads the attended slice tokens back
   with the slice weights it was assigned in step 1.

The cost is linear in the number of points; only step 2 is quadratic, in the
number of slices.
"""

from __future__ import annotations

from jaxtyping import Float

import torch
from physicsnemo_ops._core.precision import PrecisionName

from . import attn_apply, attn_sdpa
from .slice_flash_encode import slice_attn_flash_encode


def slice_attention(
    x_mid: Float[torch.Tensor, "batch n_points heads dim_head"],
    fx_mid: Float[torch.Tensor, "batch n_points heads dim_head"],
    slice_weight: Float[torch.Tensor, "slices dim_head"],
    slice_bias: Float[torch.Tensor, " slices"],
    inv_tau: Float[torch.Tensor, " heads"],
    qkv_weight: Float[torch.Tensor, "three_dim_head dim_head"],
    *,
    eps: float = 1e-2,
    precision: PrecisionName | None = None,
) -> Float[torch.Tensor, "batch n_points heads dim_head"]:
    """
    Slice, attend, deslice: per-head point features in, per-head point features out.

    Parameters
    ----------
    x_mid : Float[torch.Tensor, "batch n_points heads dim_head"]
        Projected point features that decide each point's slices.
    fx_mid : Float[torch.Tensor, "batch n_points heads dim_head"]
        Projected point features that are pooled into the slice tokens.
    slice_weight : Float[torch.Tensor, "slices dim_head"]
        Weight of the slice projection (``nn.Linear`` layout), shared by the
        heads.
    slice_bias : Float[torch.Tensor, " slices"]
        Bias of the slice projection.
    inv_tau : Float[torch.Tensor, " heads"]
        Inverse temperature of each head (``heads`` elements in any shape).
        A point's slice weights are
        ``softmax_s((x_mid . slice_weight[s] + slice_bias[s]) * inv_tau[head])``.
    qkv_weight : Float[torch.Tensor, "three_dim_head dim_head"]
        Weight of the bias-free projection of a slice token to its query, key
        and value, ``(3 * dim_head, dim_head)``.
    eps : float, optional
        Added to each slice's total weight before the slice token is
        normalized, so an empty slice gives zero and not a division by zero.
    precision : {"ieee", "tf32x3", "tf32"} or None, optional
        Float32 matmul precision of ``attn_sdpa`` and ``attn_apply``; None
        takes their default.

    Returns
    -------
    Float[torch.Tensor, "batch n_points heads dim_head"]
        Attended point features, for the model's output projection.
    """
    inv_tau = inv_tau.reshape(-1).float()

    # 1. Slice. The op returns each slice's weighted feature sum and its total weight.
    feature_sum, weight_sum = slice_attn_flash_encode(
        x_mid, fx_mid, slice_weight, slice_bias, inv_tau
    )
    tokens = (feature_sum / (weight_sum[..., None] + eps)).to(fx_mid.dtype)

    # 2. Attention among the slice tokens, (batch, heads, slices, dim_head).
    q, k, v = torch.nn.functional.linear(tokens, qkv_weight.to(tokens.dtype)).chunk(3, dim=-1)
    tokens = attn_sdpa(q, k, v, precision=precision)

    # 3. Deslice. The same slice weights as step 1, written as attention of
    #    each point over the slices: keys are the slice projection and
    #    key_bias its bias, both scaled by the head's temperature.
    keys = (slice_weight * inv_tau[:, None, None]).to(x_mid.dtype)  # (heads, slices, dim_head)
    out: torch.Tensor = attn_apply(
        x_mid,
        keys.expand(x_mid.shape[0], -1, -1, -1).contiguous(),
        tokens,
        scale=1.0,
        key_bias=(slice_bias * inv_tau[:, None])[None],
        precision=precision,
    )
    return out
