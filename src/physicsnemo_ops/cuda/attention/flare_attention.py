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

A forward-only reference implementation for CUDA arrays with NumPy-style
methods (CuPy). It has no parameters: the caller owns the learned queries and
whatever produces the keys and values of its points. Two steps, one op each:

1. Pool (``attn_lse_reduce``): the ``S`` queries attend over all the points,
   which gives ``S`` pooled tokens per head.
2. Read back (``attn_apply``): every point attends over the ``S`` queries and
   reads the pooled tokens.
"""

from __future__ import annotations

from typing import Any

from physicsnemo_ops._core.precision import PrecisionName

from . import attn_apply, attn_lse_reduce


def flare_attention(
    queries: Any,
    keys: Any,
    values: Any,
    *,
    scale: float | None = None,
    precision: PrecisionName | None = None,
    stream: int | None = None,
) -> Any:
    """
    Pool the points into the queries, then let every point read them back.

    Parameters
    ----------
    queries : array-like (CUDA)
        Learned queries, shape (B or 1, H, S, D); a leading 1 is shared by
        the batch.
    keys : array-like (CUDA)
        Keys of the points, shape (B, N, H, D).
    values : array-like (CUDA)
        Values of the points, shape (B, N, H, D).
    scale : float or None, optional
        Attention scale of both steps; None is ``1 / sqrt(D)``.
    precision : {"ieee", "tf32x3", "tf32"} or None, optional
        Float32 matmul precision of the two ops; None takes their default.
    stream : int, optional
        Raw cudaStream_t handle. Defaults to the producing provider's
        current stream.

    Returns
    -------
    array-like (CUDA)
        Attended point features, shape (B, N, H, D).
    """
    queries = queries.astype(keys.dtype)
    if queries.shape[0] != keys.shape[0]:
        queries = queries.repeat(keys.shape[0], axis=0)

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
