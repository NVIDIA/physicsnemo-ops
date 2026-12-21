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
JAX frontend: jit/grad/vmap-compatible ops via XLA FFI custom calls.

Importing this package registers the compiled FFI handlers with JAX. Requires
jax >= 0.5. Install with ``pip install physicsnemo-ops[jax]``.
"""

import warnings

try:
    import jax
except ImportError as e:
    raise ImportError(
        "physicsnemo_ops.jax requires JAX (>= 0.5). "
        "Install it with: pip install physicsnemo-ops[jax]"
    ) from e

from physicsnemo_ops import _backend

# The backend's XLA FFI handlers, when it is in use at import time. Ops route
# to them only while _backend.enabled() (jax/_dispatch.py), so setting
# PNO_IMPL=-backend later still takes the other implementations.
_registrations = _backend.module().ffi_registrations() if _backend.enabled() else {}

try:
    for _name, _capsule in _registrations.items():
        jax.ffi.register_ffi_target(_name, _capsule, platform="CUDA")
except Exception as _e:  # noqa: BLE001 — CPU-only jax installs may reject the
    # CUDA platform; the ops still work via their native-CPU fallbacks.
    warnings.warn(
        f"physicsnemo_ops.jax: CUDA FFI registration unavailable ({_e}); "
        "ops will use native-CPU fallbacks",
        RuntimeWarning,
        stacklevel=2,
    )

from physicsnemo_ops.ops.scatter import IndexPlan
from physicsnemo_ops.ops.sdf import SdfStructure

from .attention import attn_apply, attn_lse_reduce, attn_sdpa
from .attention.slice_attention import slice_attn_softmax_reduce
from .attention.slice_flash_encode import slice_attn_flash_encode
from .epilogue import epilogue
from .farthest_point_sampling import farthest_point_sampling
from .fused_mlp import fused_mlp
from .knn import knn
from .layer_norm import layer_norm, rms_norm
from .radius_search import radius_search, radius_search_csr
from .scatter import gather_rows, index_plan, scatter
from .sdf import sdf_build, sdf_query, signed_distance_field
from .segment_csr import gather_csr, segment_csr
from .unique_rows import lookup_rows, unique_rows

__all__ = [
    "IndexPlan",
    "SdfStructure",
    "attn_apply",
    "attn_lse_reduce",
    "attn_sdpa",
    "epilogue",
    "farthest_point_sampling",
    "fused_mlp",
    "gather_csr",
    "gather_rows",
    "index_plan",
    "knn",
    "layer_norm",
    "lookup_rows",
    "radius_search",
    "radius_search_csr",
    "rms_norm",
    "scatter",
    "sdf_build",
    "sdf_query",
    "segment_csr",
    "signed_distance_field",
    "slice_attn_flash_encode",
    "slice_attn_softmax_reduce",
    "unique_rows",
]
