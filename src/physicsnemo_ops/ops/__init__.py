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
The definition of every public op (framework-free).

One module per op family, named like the frontend modules. Each registers an
``OpDef`` whose ``name`` is the public function name. Every frontend validates
its calls and takes output shapes and dtypes from these definitions.
Importing this package populates the ``OPS`` registry.
"""

from physicsnemo_ops._core.registry import OPS

from .attention import ATTN_APPLY, ATTN_LSE_REDUCE, ATTN_SDPA
from .epilogue import EPILOGUE
from .farthest_point_sampling import FARTHEST_POINT_SAMPLING
from .fused_mlp import FUSED_MLP
from .knn import KNN
from .layer_norm import LAYER_NORM, RMS_NORM
from .radius_search import RADIUS_SEARCH, RADIUS_SEARCH_CSR
from .scatter import GATHER_ROWS, INDEX_PLAN, SCATTER
from .sdf import SDF_BUILD, SDF_QUERY, SIGNED_DISTANCE_FIELD, SdfStructure
from .segment_csr import GATHER_CSR, SEGMENT_CSR
from .slice_attention import SLICE_ATTN_SOFTMAX_REDUCE
from .slice_flash_encode import SLICE_ATTN_FLASH_ENCODE
from .unique_rows import LOOKUP_ROWS, UNIQUE_ROWS

__all__ = [
    "ATTN_APPLY",
    "ATTN_LSE_REDUCE",
    "ATTN_SDPA",
    "EPILOGUE",
    "FARTHEST_POINT_SAMPLING",
    "FUSED_MLP",
    "GATHER_CSR",
    "GATHER_ROWS",
    "INDEX_PLAN",
    "KNN",
    "LAYER_NORM",
    "LOOKUP_ROWS",
    "OPS",
    "RADIUS_SEARCH",
    "RADIUS_SEARCH_CSR",
    "RMS_NORM",
    "SCATTER",
    "SDF_BUILD",
    "SDF_QUERY",
    "SEGMENT_CSR",
    "SIGNED_DISTANCE_FIELD",
    "SLICE_ATTN_FLASH_ENCODE",
    "SLICE_ATTN_SOFTMAX_REDUCE",
    "UNIQUE_ROWS",
    "SdfStructure",
]
