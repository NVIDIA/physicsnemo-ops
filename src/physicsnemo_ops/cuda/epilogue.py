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

"""Generic CUDA-array ``epilogue``, run through the torch frontend."""

from __future__ import annotations

from typing import Any

from physicsnemo_ops._core import as_device_view, resolve_stream
from physicsnemo_ops._core.dtypes import DType
from physicsnemo_ops.ops.epilogue import EPILOGUE
from physicsnemo_ops.ops.fused_mlp import Activation, resolve_activation

from . import _via_torch


def epilogue(
    y: Any,
    *,
    bias: Any = None,
    activation: str | int | Activation = "identity",
    residual: Any = None,
    scale: float | None = None,
    out_dtype: Any = None,
    negative_slope: float = 0.01,
    stream: int | None = None,
) -> Any:
    """
    Apply ``(act(y * scale + bias) + residual).astype(out_dtype)``.

    The tail of a layer: scale, bias, activation, residual and cast in one
    call. ``fused_mlp`` takes ``scale``, ``residual`` and ``out_dtype``
    directly and applies this to its result.

    Parameters
    ----------
    y : array-like (CUDA)
        Input; the last axis is the channel axis.
    bias : array-like (CUDA) or None, optional
        Per-channel bias, y's dtype.
    activation : str or int or Activation, optional
        As for ``fused_mlp`` (``"identity"`` by default).
    residual : array-like (CUDA) or None, optional
        Added after the activation; y's shape, ``out_dtype``.
    scale : float or None, optional
        Multiplies y before the bias (default 1).
    out_dtype : dtype or None, optional
        Output dtype (default: y's).
    negative_slope : float, optional
        Slope for ``leaky_relu``.
    stream : int, optional
        Raw cudaStream_t to launch on (defaults to the producer's stream).

    Returns
    -------
    array-like (CUDA)
        The result, y's shape, ``out_dtype``.
    """
    launch_stream = stream if stream is not None else resolve_stream(y)
    y_view = as_device_view(y, launch_stream)
    out_torch = _via_torch.torch_dtype(out_dtype)
    code = y_view.dtype if out_torch is None else DType[str(out_torch).rpartition(".")[2].upper()]
    EPILOGUE.validate(
        y_view,
        as_device_view(bias, launch_stream) if bias is not None else None,
        as_device_view(residual, launch_stream) if residual is not None else None,
        code,
        scale,
    )
    return _via_torch.call_op(
        "epilogue",
        y,
        bias=bias,
        activation=resolve_activation(activation, "epilogue"),
        residual=residual,
        scale=scale,
        out_dtype=out_torch,
        negative_slope=negative_slope,
        stream=launch_stream,
    )
