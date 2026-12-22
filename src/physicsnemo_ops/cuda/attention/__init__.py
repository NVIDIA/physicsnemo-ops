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
Generic CUDA-array frontend for the attention ops (forward only).

The ops, the same in every frontend (here each also takes ``stream``):

``attn_sdpa(q, k, v)``
    Scaled dot-product attention: every query attends over every key.
``attn_lse_reduce(q, k, v)``
    The same math, for pooling many tokens into a few query rows.
``attn_apply(kq, keys, values, key_bias=None)``
    Every token attends over a small set of keys.
``slice_attn_softmax_reduce(logits, fx)``
    Slice encode from slice logits the model computed: the unnormalized
    per-slice sums of physics attention.
``slice_attn_flash_encode(x_mid, fx_mid, w_slice, bias, inv_tau)``
    Slice encode that computes the slice logits from the projection too.

Two reference compositions show how they combine:
``physics_attention.slice_attention`` (Transolver) and
``flare_attention.flare_attention`` (FLARE).
"""

from .slice_attention import (
    attn_apply,
    attn_lse_reduce,
    attn_sdpa,
    slice_attn_softmax_reduce,
)
from .slice_flash_encode import slice_attn_flash_encode

# isort: split
# Imported last: the FLARE module imports the ops above. The
# ``flare_attention`` submodule stays importable by its full dotted path.
from .flare_attention import flare_attention

__all__ = [
    "attn_apply",
    "attn_lse_reduce",
    "attn_sdpa",
    "flare_attention",
    "slice_attn_flash_encode",
    "slice_attn_softmax_reduce",
]
