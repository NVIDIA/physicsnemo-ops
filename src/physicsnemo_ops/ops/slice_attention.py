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
Abstract ``slice_attn_softmax_reduce`` op definition.

The slice encode of physics attention (Transolver), from slice logits the
caller computed.

    slice_attn_softmax_reduce(logits[B, N, H, S], fx[B, N, H, D],
                              bias[H, S] = None, scale[H elements] = None)
        -> token_partial[B, H, S, D], norm_partial[B, H, S]
           (and, on request, the weights w[B, N, H, S])

``w = softmax_S(logits * scale + bias)``, ``token_partial = sum_n w * fx`` and
``norm_partial = sum_n w``.

Notes
-----
Semantics shared by all frontends:

* The two partial sums are UNNORMALIZED. The caller divides them to get the
  slice tokens: ``slice_token = token_partial / (norm_partial + eps)[..., None]``.
  They are sums over the ``N`` tokens, so the partials of disjoint sets of
  tokens add up to the partials of their union.
* ``scale`` is a per-head multiplier with ``H`` elements in any shape and any
  dtype.
* Operands are float16, bfloat16, float32 or float64 and share one dtype
  (``scale`` excepted). The partials are float32 (float64 for float64
  inputs); the weights have the input dtype.
* Results are bitwise deterministic run to run.
"""

from __future__ import annotations

from physicsnemo_ops._core.array import ArraySpec, same_device
from physicsnemo_ops._core.dtypes import DType, dtype_name
from physicsnemo_ops._core.registry import OpDef, register

_FLOATS = (DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32, DType.FLOAT64)


def acc_dtype(x_dtype: DType) -> DType:
    """
    Dtype of the partial outputs for a given input dtype.

    Parameters
    ----------
    x_dtype : DType
        Input dtype.

    Returns
    -------
    DType
        ``FLOAT64`` for ``FLOAT64`` inputs, ``FLOAT32`` otherwise.
    """
    return DType.FLOAT64 if x_dtype == DType.FLOAT64 else DType.FLOAT32


def _encode_workspace_bytes(
    batch: int,
    n_tokens: int,
    heads: int,
    slices: int,
    dim_head: int,
    x_dtype: DType,
    device: int = -1,
) -> int:
    """
    Query the backend workspace requirement for encode.

    Parameters
    ----------
    batch : int
        Batch size.
    n_tokens : int
        Tokens per batch item.
    heads : int
        Number of attention heads.
    slices : int
        Number of physics slices.
    dim_head : int
        Feature dimension per head.
    x_dtype : DType
        Input dtype.
    device : int
        CUDA device ordinal (-1 = current).

    Returns
    -------
    int
        Required workspace size in bytes.
    """
    from physicsnemo_ops import _C

    return int(
        _C.slice_attn_encode_workspace_size(
            batch, n_tokens, heads, slices, dim_head, int(x_dtype), device
        )
    )


def _softmax_reduce_abstract_eval(
    logits_shape: tuple[int, ...],
    fx_shape: tuple[int, ...],
    x_dtype: DType,
    return_weights: bool = False,
) -> tuple[tuple[tuple[int, ...], DType], ...]:
    """
    Compute softmax-reduce output shapes and dtypes.

    Parameters
    ----------
    logits_shape : tuple of int
        Pre-softmax logits shape ``(B, N, H, S)``.
    fx_shape : tuple of int
        Projected feature shape ``(B, N, H, D)``.
    x_dtype : DType
        Input dtype.
    return_weights : bool, optional
        Also describe the softmax weights.

    Returns
    -------
    tuple
        ``(((B, H, S, D), acc), ((B, H, S), acc))`` with ``acc`` from
        `acc_dtype`; with ``return_weights``, a third pair
        ``((B, N, H, S), x_dtype)``.
    """
    batch, _, heads, slices = logits_shape
    acc = acc_dtype(x_dtype)
    partials = (
        ((batch, heads, slices, fx_shape[3]), acc),
        ((batch, heads, slices), acc),
    )
    if not return_weights:
        return partials
    return (*partials, (tuple(logits_shape), x_dtype))


def _check_rowwise(op: str, name: str, view: ArraySpec) -> None:
    """
    Validate a (B, N, H, K) view whose innermost two dims are contiguous.

    Parameters
    ----------
    op : str
        Op name for error messages.
    name : str
        Argument name for error messages.
    view : ArraySpec
        The view to check; token/batch strides are free (strided views are
        accepted).

    Raises
    ------
    ValueError
        If the innermost two dims are not contiguous.
    """
    strides = view.strides
    if strides is None:
        return
    if strides[3] != 1:
        raise ValueError(f"{op}: {name}'s innermost dim must be contiguous")


def _softmax_reduce_validate(
    logits: ArraySpec,
    fx: ArraySpec,
    bias: ArraySpec | None = None,
    scale: ArraySpec | None = None,
) -> None:
    """
    Validate softmax-reduce arguments.

    Parameters
    ----------
    logits : ArraySpec
        Pre-softmax slice logits, shape ``(B, N, H, S)``.
    fx : ArraySpec
        Projected features, shape ``(B, N, H, D)``.
    bias : ArraySpec, optional
        Slice-projection bias, shape ``(H, S)``, added pre-softmax.
    scale : ArraySpec, optional
        Per-head logit multiplier: ``H`` elements in any shape and any
        dtype, on the device of ``logits``.

    Raises
    ------
    TypeError
        If a dtype is unsupported or mismatched.
    ValueError
        If shapes, devices or contiguity are invalid.
    """
    op = "slice_attn_softmax_reduce"
    if logits.dtype not in _FLOATS:
        raise TypeError(f"{op}: unsupported logits dtype {dtype_name(logits.dtype)}")
    if len(logits.shape) != 4 or len(fx.shape) != 4:
        raise ValueError(f"{op}: expected logits (B, N, H, S) and fx (B, N, H, D)")
    if fx.shape[:3] != logits.shape[:3]:
        raise ValueError(f"{op}: fx {fx.shape} must share logits' (B, N, H) {logits.shape[:3]}")
    if fx.dtype != logits.dtype:
        raise TypeError(f"{op}: fx must match logits' dtype {dtype_name(logits.dtype)}")
    _check_rowwise(op, "logits", logits)
    _check_rowwise(op, "fx", fx)
    if not same_device(logits, fx, *(a for a in (bias,) if a is not None)):
        raise ValueError(f"{op}: fx and bias must be on the device of logits")
    if bias is not None:
        if bias.shape != (logits.shape[2], logits.shape[3]) or bias.dtype != logits.dtype:
            raise ValueError(f"{op}: bias must be (H, S) in logits' dtype")
        if not bias.is_c_contiguous():
            raise ValueError(f"{op}: bias must be C-contiguous")
    if scale is not None:
        heads = logits.shape[2]
        if scale.numel != heads:
            raise ValueError(
                f"{op}: scale must have H = {heads} elements, got shape {tuple(scale.shape)}"
            )
        if not same_device(scale, logits):
            raise ValueError(f"{op}: scale must be on the device of logits")


SLICE_ATTN_SOFTMAX_REDUCE = register(
    OpDef(
        name="slice_attn_softmax_reduce",
        data_dtypes=_FLOATS,
        index_dtypes=(),
        abstract_eval=_softmax_reduce_abstract_eval,
        validate=_softmax_reduce_validate,
        workspace_bytes=_encode_workspace_bytes,
        notes=__doc__ or "",
    )
)
