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
Generic frontend: zero-copy ops over CUDA-array-interface / DLPack objects.

Accepts anything exposing ``__cuda_array_interface__`` or ``__dlpack__``
(CuPy, ...). Raw and non-differentiable — this is the escape hatch
and the reference implementation of the stream/allocator contract.
"""

from .attention import (
    attn_apply,
    attn_lse_reduce,
    attn_sdpa,
    slice_attn_flash_encode,
    slice_attn_softmax_reduce,
)
from .knn import knn
from .radius_search import radius_search

__all__ = [
    "attn_apply",
    "attn_lse_reduce",
    "attn_sdpa",
    "knn",
    "radius_search",
    "slice_attn_flash_encode",
    "slice_attn_softmax_reduce",
]
