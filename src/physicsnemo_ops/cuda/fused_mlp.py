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
Generic CUDA frontend for the fused MLP forward.

Accepts any object exposing ``__cuda_array_interface__`` or ``__dlpack__``
(CuPy, ...). Raw and non-differentiable — the escape hatch frontend.
"""

from __future__ import annotations

import math
from typing import Any

from physicsnemo_ops import _C
from physicsnemo_ops._core import (
    allocate_like,
    allocate_workspace_like,
    as_device_view,
    launch_on,
    resolve_stream,
)
from physicsnemo_ops._core.precision import fused_mlp_route
from physicsnemo_ops.ops.fused_mlp import (
    FUSED_MLP,
    Activation,
    backend_alignment,
    backend_serves,
    resolve_activation,
)

from . import _via_torch


def fused_mlp(
    x: Any,
    weights: list[Any],
    biases: list[Any | None] | None = None,
    *,
    activation: str | int | Activation = "silu",
    last_activation: bool = False,
    negative_slope: float = 0.01,
    allow_tf32: bool = True,
    scale: float | None = None,
    residual: Any = None,
    out_dtype: Any = None,
    stream: int | None = None,
) -> Any:
    """
    Stack of ``Linear -> act`` layers as one op.

    Parameters
    ----------
    x : array-like (CUDA)
        Input ``(..., in_features)``, C-contiguous, in any of the four float
        dtypes; leading dimensions fold into the row axis.
    weights : list of array-like (CUDA)
        One weight ``(out_l, in_l)`` per layer, in nn.Linear layout, in
        ``x``'s dtype.
    biases : list of array-like or None, optional
        Per-layer biases ``(out_l,)``; ``None`` entries mean no bias.
    activation : str or int or Activation, optional
        Activation between layers (default ``"silu"``).
    last_activation : bool, optional
        Apply the activation after the last layer too.
    negative_slope : float, optional
        Slope for ``leaky_relu``.
    allow_tf32 : bool, optional
        False runs float32 at full precision.
    scale : float or None, optional
        Multiplies the result (see ``epilogue``).
    residual : array-like (CUDA) or None, optional
        Added to the scaled result.
    out_dtype : dtype or None, optional
        Output dtype (default: ``x``'s).
    stream : int, optional
        Raw cudaStream_t handle; defaults to the producer's current stream.

    Returns
    -------
    array-like (CUDA)
        ``(..., out_features)`` allocated with x's framework.

    Raises
    ------
    ValueError
        On shape or layer problems.
    TypeError
        On dtype problems.
    """
    act = resolve_activation(activation)
    if biases is None:
        biases = [None] * len(weights)
    launch_stream = stream if stream is not None else resolve_stream(x)
    xv = as_device_view(x, launch_stream)
    wv = [as_device_view(w, launch_stream) for w in weights]
    bv = [as_device_view(b, launch_stream) if b is not None else None for b in biases]
    FUSED_MLP.validate(xv, wv, bv, act, last_activation)
    rows = math.prod(xv.shape[:-1])
    widths = [xv.shape[-1], *(w.shape[0] for w in wv)]
    align = backend_alignment()
    # The backend runs the plain call it serves. Everything else goes through
    # the torch frontend, which has the fallbacks and honours the route.
    direct = (
        scale is None
        and residual is None
        and out_dtype is None
        and allow_tf32
        and fused_mlp_route() != "exact"
        and backend_serves(xv.dtype, widths, False)
        and all(v.ptr % align == 0 for v in (xv, *wv, *bv) if v is not None)
    )
    if not direct:
        return _via_torch.call_op(
            "fused_mlp",
            x,
            list(weights),
            list(biases),
            activation=act,
            last_activation=last_activation,
            negative_slope=negative_slope,
            allow_tf32=allow_tf32,
            scale=scale,
            residual=residual,
            out_dtype=_via_torch.torch_dtype(out_dtype),
            stream=launch_stream,
        )
    out_shape, out_dtype = FUSED_MLP.abstract_eval(xv.shape, xv.dtype, widths[-1])
    ws_bytes = int(
        _C.fused_mlp_fwd_workspace_size(
            rows,
            int(xv.dtype),
            widths,
            int(act),
            float(negative_slope),
            bool(last_activation),
        )
    )
    with launch_on(x, launch_stream):
        out = allocate_like(x, out_shape, out_dtype)
        ov = as_device_view(out, launch_stream)
        ws_ptr = 0
        if ws_bytes:
            workspace = allocate_workspace_like(x, ws_bytes)
            ws_ptr = as_device_view(workspace, launch_stream).ptr
        _C.fused_mlp_fwd(
            ov.ptr,
            xv.ptr,
            rows,
            widths,
            [w.ptr for w in wv],
            [b.ptr if b is not None else 0 for b in bv],
            int(xv.dtype),
            int(act),
            float(negative_slope),
            bool(last_activation),
            ws_ptr,
            ws_bytes,
            launch_stream,
            xv.device_id,
        )
    return out
