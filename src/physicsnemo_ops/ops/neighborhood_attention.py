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
Abstract definition of 2D neighborhood attention.

    attn_na2d(q[B, H, W, heads, D], k[B, H, W, heads, D], v[B, H, W, heads, D],
              kernel_h, kernel_w, scale)
        -> out[B, H, W, heads, D], lse[B, heads, H, W] f32

Notes
-----
Semantics shared by all frontends:

* NATTEN's ``na2d`` with dilation 1, not causal: query ``(y, x)`` attends to
  the ``kernel_h x kernel_w`` keys of the window centred on it, shifted inside
  the grid at the borders, so every query sees exactly ``kernel_h * kernel_w``
  keys. ``out = softmax(q k^T * scale) v`` over that window.
* ``kernel_h`` and ``kernel_w`` are odd, at least 1 and at most ``H`` and
  ``W``.
* Operands are float16, bfloat16, float32 or float64 and share one shape,
  dtype and device; ``out`` has that dtype.
* ``scale`` is a finite number (frontends default it to ``1 / sqrt(D)``).
* The log-sum-exp ``lse`` of the scaled logits is float32 and
  non-differentiable.
* The backend reports which calls it serves (``_C.attn_na2d_serves``: dtype,
  head dim, precision, device kind); other calls run on the other
  implementations.
"""

from __future__ import annotations

import math

from physicsnemo_ops._core.array import ArraySpec, same_device
from physicsnemo_ops._core.dtypes import DType, dtype_name
from physicsnemo_ops._core.registry import OpDef, register

_FLOATS = (DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32, DType.FLOAT64)


def _na2d_validate(
    q: ArraySpec, k: ArraySpec, v: ArraySpec, kernel_h: int, kernel_w: int, scale: float
) -> None:
    """
    Validate attn_na2d arguments.

    Parameters
    ----------
    q : ArraySpec
        Queries ``(B, H, W, heads, D)``.
    k : ArraySpec
        Keys, same shape as ``q``.
    v : ArraySpec
        Values, same shape as ``q``.
    kernel_h : int
        Window height.
    kernel_w : int
        Window width.
    scale : float
        Attention scale.

    Raises
    ------
    TypeError
        If a dtype is unsupported or the dtypes differ.
    ValueError
        If shapes or devices disagree, a window size is even, below 1 or
        larger than the grid, or ``scale`` is not a finite number.
    """
    op = "attn_na2d"
    if q.dtype not in _FLOATS:
        raise TypeError(f"{op}: unsupported dtype {dtype_name(q.dtype)}")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise TypeError(
            f"{op}: q/k/v dtypes must match, got {dtype_name(q.dtype)}, "
            f"{dtype_name(k.dtype)}, {dtype_name(v.dtype)}"
        )
    if not same_device(q, k, v):
        raise ValueError(f"{op}: q/k/v must be on the same device")
    if len(q.shape) != 5:
        raise ValueError(f"{op}: q must be 5-D (B, H, W, heads, D), got shape {tuple(q.shape)}")
    if tuple(k.shape) != tuple(q.shape) or tuple(v.shape) != tuple(q.shape):
        raise ValueError(
            f"{op}: q/k/v shapes must match, got {tuple(q.shape)}, {tuple(k.shape)}, "
            f"{tuple(v.shape)}"
        )
    if kernel_h < 1 or kernel_w < 1 or kernel_h % 2 == 0 or kernel_w % 2 == 0:
        raise ValueError(f"{op}: kernel sizes must be odd and >= 1, got ({kernel_h}, {kernel_w})")
    if kernel_h > q.shape[1] or kernel_w > q.shape[2]:
        raise ValueError(
            f"{op}: kernel ({kernel_h}, {kernel_w}) exceeds the spatial extent "
            f"{tuple(q.shape[1:3])}"
        )
    if not isinstance(scale, (int, float)) or not -math.inf < scale < math.inf:
        raise ValueError(f"{op}: scale must be a finite number")


def _na2d_abstract_eval(
    q_shape: tuple[int, ...], x_dtype: DType
) -> tuple[tuple[tuple[int, ...], DType], tuple[tuple[int, ...], DType]]:
    """
    Compute attn_na2d output shapes and dtypes.

    Parameters
    ----------
    q_shape : tuple of int
        Query shape ``(B, H, W, heads, D)``.
    x_dtype : DType
        Input dtype.

    Returns
    -------
    tuple
        ``((B, H, W, heads, D), x_dtype)`` for ``out`` and
        ``((B, heads, H, W), FLOAT32)`` for the LSE.
    """
    batch, height, width, heads, _ = q_shape
    return ((tuple(q_shape), x_dtype), ((batch, heads, height, width), DType.FLOAT32))


ATTN_NA2D = register(
    OpDef(
        name="attn_na2d",
        data_dtypes=_FLOATS,
        index_dtypes=(),
        abstract_eval=_na2d_abstract_eval,
        validate=_na2d_validate,
        workspace_bytes=None,
        notes=__doc__ or "",
    )
)
