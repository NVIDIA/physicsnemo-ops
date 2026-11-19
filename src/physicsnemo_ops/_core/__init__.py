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

"""Framework-agnostic dispatch internals: array views, streams, allocation, registry."""

from .alloc import allocate_like, allocate_workspace_like, launch_on
from .array import CPU_DEVICE, ArraySpec, DeviceArrayView, as_device_view, same_device
from .dtypes import DType, dtype_name, is_int, itemsize, np_typestr
from .registry import OPS, OpDef
from .stream import resolve_stream

__all__ = [
    "CPU_DEVICE",
    "OPS",
    "ArraySpec",
    "DType",
    "DeviceArrayView",
    "OpDef",
    "allocate_like",
    "allocate_workspace_like",
    "as_device_view",
    "dtype_name",
    "is_int",
    "itemsize",
    "launch_on",
    "np_typestr",
    "resolve_stream",
    "same_device",
]
