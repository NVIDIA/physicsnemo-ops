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

"""Generic CUDA-array ``layer_norm`` / ``rms_norm``, run through the torch frontend."""

from __future__ import annotations

from typing import Any

from physicsnemo_ops._core import as_device_view, resolve_stream
from physicsnemo_ops.ops.layer_norm import LAYER_NORM, RMS_NORM

from . import _via_torch


def layer_norm(
    x: Any,
    weight: Any = None,
    bias: Any = None,
    *,
    eps: float = 1e-5,
    residual: Any = None,
    return_residual: bool = False,
    stream: int | None = None,
) -> Any:
    """
    Layer norm over the last axis, with an optional residual add.

    Parameters
    ----------
    x : array-like (CUDA)
        Input; the last axis is normalized.
    weight : array-like (CUDA) or None, optional
        Per-channel scale.
    bias : array-like (CUDA) or None, optional
        Per-channel shift.
    eps : float, optional
        Added to the variance.
    residual : array-like (CUDA) or None, optional
        Added to ``x`` before the normalization (``h = x + residual``).
    return_residual : bool, optional
        Also return ``h``.
    stream : int, optional
        Raw cudaStream_t to launch on (defaults to the producer's stream).

    Returns
    -------
    array-like (CUDA) or tuple
        ``out``, or ``(out, h)`` when ``return_residual``.
    """
    launch_stream = stream if stream is not None else resolve_stream(x)
    LAYER_NORM.validate(
        *(
            as_device_view(a, launch_stream) if a is not None else None
            for a in (x, weight, bias, residual)
        )
    )
    return _via_torch.call_op(
        "layer_norm",
        x,
        weight,
        bias,
        eps=eps,
        residual=residual,
        return_residual=return_residual,
        stream=launch_stream,
    )


def rms_norm(
    x: Any,
    weight: Any = None,
    *,
    eps: float = 1e-5,
    residual: Any = None,
    return_residual: bool = False,
    stream: int | None = None,
) -> Any:
    """
    RMS norm over the last axis, with an optional residual add.

    Parameters
    ----------
    x : array-like (CUDA)
        Input; the last axis is normalized.
    weight : array-like (CUDA) or None, optional
        Per-channel scale.
    eps : float, optional
        Added to the variance.
    residual : array-like (CUDA) or None, optional
        Added to ``x`` before the normalization (``h = x + residual``).
    return_residual : bool, optional
        Also return ``h``.
    stream : int, optional
        Raw cudaStream_t to launch on (defaults to the producer's stream).

    Returns
    -------
    array-like (CUDA) or tuple
        ``out``, or ``(out, h)`` when ``return_residual``.
    """
    launch_stream = stream if stream is not None else resolve_stream(x)
    RMS_NORM.validate(
        *(
            as_device_view(a, launch_stream) if a is not None else None
            for a in (x, weight, None, residual)  # no bias
        )
    )
    return _via_torch.call_op(
        "rms_norm",
        x,
        weight,
        eps=eps,
        residual=residual,
        return_residual=return_residual,
        stream=launch_stream,
    )
