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
Abstract ``slice_attn_flash_encode`` op definition.

The slice encode of GeoTransolver, from the slice projection to the per-slice
partial sums.

    slice_attn_flash_encode(x_mid[B, N, H, D], fx_mid[B, N, H, D],
                            w_slice[S, D], bias[S], inv_tau[H elements])
        -> acc[B, H, S, D], colsum[B, H, S]

``l = (x_mid . w_slice^T + bias) * inv_tau[h]``, ``p = softmax_S(l)``,
``acc = sum_n p * fx_mid`` and ``colsum = sum_n p``, both UNNORMALIZED: the
caller divides.

Notes
-----
Semantics shared by all frontends:

* ``x_mid`` and ``fx_mid`` are float16, bfloat16, float32 or float64 and have
  one shape. ``acc`` and ``colsum`` are float32 (float64 for float64
  ``x_mid``).
* ``w_slice`` and ``bias`` are shared by the heads and may have any dtype:
  the op casts them to ``x_mid``'s. ``bias`` is scaled by ``inv_tau`` like
  the projection.
* ``inv_tau`` has ``H`` elements in any shape and any dtype.
* All operands are on one device.
* Differentiable in every array operand.
"""

from __future__ import annotations

from physicsnemo_ops._core.array import ArraySpec, same_device
from physicsnemo_ops._core.dtypes import DType, dtype_name
from physicsnemo_ops._core.registry import OpDef, register

from .slice_attention import _FLOATS, acc_dtype


def _validate(
    x_mid: ArraySpec,
    fx_mid: ArraySpec,
    w_slice: ArraySpec,
    bias: ArraySpec,
    inv_tau: ArraySpec,
) -> None:
    """
    Validate slice flash encode arguments.

    Parameters
    ----------
    x_mid : ArraySpec
        Slice-logit features, shape ``(B, N, H, D)``, floating.
    fx_mid : ArraySpec
        Point features, shape ``(B, N, H, D)``, floating.
    w_slice : ArraySpec
        Slice projection, shape ``(S, D)``.
    bias : ArraySpec
        Slice bias, shape ``(S,)``.
    inv_tau : ArraySpec
        Inverse temperatures, ``H`` elements in any shape.

    Raises
    ------
    TypeError
        If ``x_mid`` or ``fx_mid`` has an unsupported dtype.
    ValueError
        If shapes or devices are invalid.
    """
    op = "slice_attn_flash_encode"
    if x_mid.ndim != 4 or fx_mid.shape != x_mid.shape:
        raise ValueError(
            f"{op}: x_mid and fx_mid must be (B, N, H, D) of one shape, got "
            f"{tuple(x_mid.shape)} and {tuple(fx_mid.shape)}"
        )
    if x_mid.dtype not in _FLOATS or fx_mid.dtype not in _FLOATS:
        raise TypeError(
            f"{op}: x_mid and fx_mid must be floating, got {dtype_name(x_mid.dtype)} and {dtype_name(fx_mid.dtype)}"
        )
    heads, dim = x_mid.shape[2], x_mid.shape[3]
    if w_slice.ndim != 2 or w_slice.shape[1] != dim or bias.shape != w_slice.shape[:1]:
        raise ValueError(
            f"{op}: w_slice must be (S, {dim}) and bias (S,), got "
            f"{tuple(w_slice.shape)} and {tuple(bias.shape)}"
        )
    if inv_tau.numel != heads:
        raise ValueError(
            f"{op}: inv_tau must have H = {heads} elements, got shape {tuple(inv_tau.shape)}"
        )
    if not same_device(x_mid, fx_mid, w_slice, bias, inv_tau):
        raise ValueError(f"{op}: all operands must be on one device")


def _abstract_eval(
    x_mid_shape: tuple[int, ...],
    w_slice_shape: tuple[int, ...],
    x_dtype: DType,
    return_lse: bool = False,
) -> tuple[tuple[tuple[int, ...], DType], ...]:
    """
    Compute slice flash encode output shapes and dtypes.

    Parameters
    ----------
    x_mid_shape : tuple of int
        Shape of ``x_mid``, ``(B, N, H, D)``.
    w_slice_shape : tuple of int
        Shape of ``w_slice``, ``(S, D)``.
    x_dtype : DType
        Dtype of ``x_mid``.
    return_lse : bool, optional
        Also describe the per-token log-sum-exp of the logits that
        implementations keep for the backward.

    Returns
    -------
    tuple
        ``(((B, H, S, D), acc), ((B, H, S), acc))`` with ``acc`` from
        `acc_dtype`; with ``return_lse``, a third pair ``((B, H, N), acc)``.
    """
    batch, n, heads, dim = x_mid_shape
    slices = w_slice_shape[0]
    acc = acc_dtype(x_dtype)
    partials = (((batch, heads, slices, dim), acc), ((batch, heads, slices), acc))
    if not return_lse:
        return partials
    return (*partials, ((batch, heads, n), acc))


SLICE_ATTN_FLASH_ENCODE = register(
    OpDef(
        name="slice_attn_flash_encode",
        data_dtypes=_FLOATS,
        index_dtypes=(),
        abstract_eval=_abstract_eval,
        validate=_validate,
        workspace_bytes=None,
        notes=__doc__ or "",
    )
)
