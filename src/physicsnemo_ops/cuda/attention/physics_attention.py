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

A forward-only reference implementation for CUDA arrays with NumPy-style
methods and operators (CuPy). It takes point features that the caller has
already projected per head, and does three steps, one op each:

1. Slice (``slice_attn_flash_encode``): every point is softly assigned to
   ``S`` slices, and the points of each slice are pooled into one slice token.
2. Attend (``attn_sdpa``): ordinary attention among the ``S`` slice tokens.
3. Deslice (``attn_apply``): every point reads the attended slice tokens back
   with the slice weights it was assigned in step 1.

It has no parameters: the caller owns the slice projection, the temperatures
and the projection to queries, keys and values.
"""

from __future__ import annotations

from typing import Any

from physicsnemo_ops._core.precision import PrecisionName

from . import attn_apply, attn_sdpa
from .slice_flash_encode import slice_attn_flash_encode


def slice_attention(
    x_mid: Any,
    fx_mid: Any,
    slice_weight: Any,
    slice_bias: Any,
    inv_tau: Any,
    qkv_weight: Any,
    *,
    eps: float = 1e-2,
    precision: PrecisionName | None = None,
    stream: int | None = None,
) -> Any:
    """
    Slice, attend, deslice: per-head point features in, per-head point features out.

    Parameters
    ----------
    x_mid : array-like (CUDA)
        Projected point features that decide each point's slices, (B, N, H, D).
    fx_mid : array-like (CUDA)
        Projected point features that are pooled into the slice tokens.
    slice_weight : array-like (CUDA)
        Weight of the slice projection, (S, D), shared by the heads.
    slice_bias : array-like (CUDA)
        Bias of the slice projection, (S,).
    inv_tau : array-like (CUDA)
        Inverse temperature of each head, float32, ``H`` elements in any
        shape. A point's slice weights are
        ``softmax_s((x_mid . slice_weight[s] + slice_bias[s]) * inv_tau[head])``.
    qkv_weight : array-like (CUDA)
        Weight of the bias-free projection of a slice token to its query, key
        and value, (3 D, D).
    eps : float, optional
        Added to each slice's total weight before the slice token is
        normalized.
    precision : {"ieee", "tf32x3", "tf32"} or None, optional
        Float32 matmul precision of ``attn_sdpa`` and ``attn_apply``; None
        takes their default.
    stream : int, optional
        Raw cudaStream_t handle. Defaults to the producing provider's
        current stream.

    Returns
    -------
    array-like (CUDA)
        Attended point features (B, N, H, D), for the caller's output
        projection.
    """
    inv_tau = inv_tau.reshape(-1)  # (H,)
    batch, dim_head = x_mid.shape[0], x_mid.shape[3]

    # 1. Slice. The op returns each slice's weighted feature sum and its total weight.
    feature_sum, weight_sum = slice_attn_flash_encode(
        x_mid, fx_mid, slice_weight, slice_bias, inv_tau, stream=stream
    )
    tokens = (feature_sum / (weight_sum[..., None] + eps)).astype(fx_mid.dtype)

    # 2. Attention among the slice tokens, (B, H, S, D); the ops take contiguous arrays.
    qkv = tokens @ qkv_weight.T.astype(tokens.dtype)
    q, k, v = (qkv[..., i * dim_head : (i + 1) * dim_head].copy() for i in range(3))
    tokens = attn_sdpa(q, k, v, precision=precision, stream=stream)

    # 3. Deslice. The same slice weights as step 1, written as attention of
    #    each point over the slices: keys are the slice projection and
    #    key_bias its bias, both scaled by the head's temperature.
    keys = (slice_weight[None] * inv_tau[:, None, None]).astype(x_mid.dtype)  # (H, S, D)
    return attn_apply(
        x_mid,
        keys[None].repeat(batch, axis=0),
        tokens,
        scale=1.0,
        key_bias=(slice_bias[None] * inv_tau[:, None])[None],
        precision=precision,
        stream=stream,
    )
