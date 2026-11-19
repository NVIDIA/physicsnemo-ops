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
Triton implementations of the torch ops (GPU only).

Written for clarity, not speed: each kernel is the straightforward algorithm
over a simple data structure built with plain torch ops. Every implementation
here registers as ``triton`` in its op's dispatch table and declines calls it
cannot serve (CPU tensors, Triton not importable), which then go to the
``native`` implementation.
"""

from __future__ import annotations

import functools


@functools.cache
def available() -> bool:
    """
    Report whether Triton can launch kernels here.

    Returns
    -------
    bool
        Triton imports and torch sees a CUDA device.
    """
    try:
        import triton  # noqa: F401

        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()
