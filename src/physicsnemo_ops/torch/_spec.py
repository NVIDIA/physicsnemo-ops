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
Describe torch tensors to the op definitions (``physicsnemo_ops.ops``).

``spec(t)`` is the only way the torch frontend hands a tensor to an
``OpDef``: shape, dtype and device, no data. It is safe while torch.compile
traces (it reads static facts only).
"""

from __future__ import annotations

import torch
from physicsnemo_ops._core.array import CPU_DEVICE, ArraySpec
from physicsnemo_ops._core.dtypes import DType

_DTYPES = {
    torch.float16: DType.FLOAT16,
    torch.bfloat16: DType.BFLOAT16,
    torch.float32: DType.FLOAT32,
    torch.float64: DType.FLOAT64,
    torch.int32: DType.INT32,
    torch.int64: DType.INT64,
}

_TORCH_DTYPES = {code: dtype for dtype, code in _DTYPES.items()}


def torch_dtype(code: DType) -> torch.dtype:
    """
    Map a `DType` to the torch dtype.

    Parameters
    ----------
    code : DType
        A dtype code, e.g. from an ``OpDef.abstract_eval`` result.

    Returns
    -------
    torch.dtype
        The torch dtype.
    """
    return _TORCH_DTYPES[code]


def dtype_code(dtype: torch.dtype) -> DType:
    """
    Map a torch dtype to its `DType`.

    Parameters
    ----------
    dtype : torch.dtype
        Any torch dtype.

    Returns
    -------
    DType or torch.dtype
        The code, or ``dtype`` itself when it has none (definitions then
        reject it by name).
    """
    return _DTYPES.get(dtype, dtype)  # type: ignore[arg-type]


def spec(t: torch.Tensor) -> ArraySpec:
    """
    Describe a tensor to an op definition.

    Parameters
    ----------
    t : torch.Tensor
        Any tensor (a fake tensor while tracing is fine).

    Returns
    -------
    ArraySpec
        Shape, dtype and device. Layout is reported as contiguous: the torch
        frontend makes its inputs contiguous before it runs an implementation.
    """
    device = t.device
    device_id: int | str
    if device.type == "cuda":
        device_id = device.index or 0
    elif device.type == "cpu":
        device_id = CPU_DEVICE
    else:
        device_id = str(device)  # e.g. "mps:0": only ever compared for equality
    return ArraySpec(tuple(t.shape), dtype_code(t.dtype), None, device_id)
