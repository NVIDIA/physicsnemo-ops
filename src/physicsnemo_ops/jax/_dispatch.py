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
Shared backend routing for the JAX frontends.

Every op routes to the CUDA FFI target only when it will actually lower for
CUDA: the default backend must be CUDA *and* no concrete operand is committed
to a non-CUDA device. Tracers carry no placement, so jit follows the default
backend (jit-to-CPU on a GPU-default process is not detected — a known
limitation).
"""

from __future__ import annotations

from typing import Any

import jax
from physicsnemo_ops import _backend

_CUDA_PLATFORMS = ("gpu", "cuda")


def use_cuda_path(*arrays: Any) -> bool:
    """
    Report whether the CUDA FFI path should serve these operands.

    Parameters
    ----------
    *arrays : Any
        Op operands; concrete ``jax.Array``s are checked for device
        placement, tracers are ignored.

    Returns
    -------
    bool
        Whether the compiled backend is in use and registered its FFI
        targets, the default JAX backend is CUDA, and no concrete operand is
        committed to a non-CUDA device.
    """
    from physicsnemo_ops.jax import _registrations

    if not (_backend.enabled() and _registrations):
        return False
    if jax.default_backend() not in _CUDA_PLATFORMS:
        return False
    for array in arrays:
        device = getattr(array, "device", None)
        platform = getattr(device, "platform", None)
        if platform is not None and platform not in _CUDA_PLATFORMS:
            return False
    return True
