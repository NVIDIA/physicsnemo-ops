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
Abstract definitions of the attention family.

    attn_sdpa(q[B, H, Nq, D], k[B, H, Nkv, D], v[B, H, Nkv, D], scale)
        -> out[B, H, Nq, D], lse[B, H, Nq] f32
    attn_lse_reduce(q, k, v, scale)       same contract as attn_sdpa
    attn_apply(kq[B, N, H, D], keys[B, H, S, D], values[B, H, S, D], scale,
               key_bias[B or 1, H, S] = None)
        -> out[B, N, H, D]

Notes
-----
Semantics shared by all frontends:

* ``out = softmax(q k^T * scale) v`` over the key axis. ``attn_apply`` is the
  token-major form over a key/value set, and may add ``key_bias`` to the
  logits of each key.
* Operands are float16, bfloat16, float32 or float64 and share one dtype and
  one device; ``out`` has that dtype. ``key_bias`` may have another dtype.
* ``scale`` is a finite number (frontends default it to ``1 / sqrt(D)``).
* The log-sum-exp ``lse`` of the scaled logits is float32 and
  non-differentiable.
* No masks, dropout or causal option.
* The backend serves a subset of the dtypes (`backend_serves`); other calls
  run on the other implementations.
"""

from __future__ import annotations

import math
from typing import Any

from physicsnemo_ops._core.array import ArraySpec, same_device
from physicsnemo_ops._core.dtypes import DType, dtype_name
from physicsnemo_ops._core.registry import OpDef, register

_FLOATS = (DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32, DType.FLOAT64)
_BACKEND_CUDA_DTYPES = (DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32)
_BACKEND_HOST_DTYPES = (DType.FLOAT32, DType.FLOAT64)


def backend_serves(dtype: Any, on_cuda: bool) -> bool:
    """
    Report whether the backend serves the attention family for a dtype.

    Parameters
    ----------
    dtype : DType or Any
        Operand dtype (a dtype with no `DType` code is never served).
    on_cuda : bool
        True for operands on a CUDA device, False for host memory.

    Returns
    -------
    bool
        True for float16/bfloat16/float32 on CUDA and float32/float64 in host
        memory.
    """
    return dtype in (_BACKEND_CUDA_DTYPES if on_cuda else _BACKEND_HOST_DTYPES)


def _validate_qkv(
    op: str, q: ArraySpec, k: ArraySpec, v: ArraySpec, scale: float, heads_dim: int
) -> None:
    """
    Validate the operands every attention op shares.

    Messages name the operands ``q``, ``k`` and ``v`` for every op.

    Parameters
    ----------
    op : str
        Op name for error messages.
    q : ArraySpec
        Queries, 4-D: batch on dim 0, heads on ``heads_dim``, ``D`` last.
    k : ArraySpec
        Keys ``(B, H, N, D)``.
    v : ArraySpec
        Values, same shape as ``k``.
    scale : float
        Attention scale.
    heads_dim : int
        Which dim of ``q`` holds the heads (1 for ``(B, H, S, D)``, 2 for
        ``(B, N, H, D)``).

    Raises
    ------
    TypeError
        If a dtype is unsupported or the dtypes differ.
    ValueError
        If devices or shapes disagree, or ``scale`` is not a finite number.
    """
    if q.dtype not in _FLOATS:
        raise TypeError(f"{op}: unsupported dtype {dtype_name(q.dtype)}")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise TypeError(
            f"{op}: q/k/v dtypes must match, got {dtype_name(q.dtype)}, "
            f"{dtype_name(k.dtype)}, {dtype_name(v.dtype)}"
        )
    if not same_device(q, k, v):
        raise ValueError(f"{op}: q/k/v must be on the same device")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"{op}: q/k/v must be 4-D")
    if tuple(k.shape) != tuple(v.shape):
        raise ValueError(
            f"{op}: k and v shapes must match, got {tuple(k.shape)} vs {tuple(v.shape)}"
        )
    if q.shape[0] != k.shape[0] or q.shape[heads_dim] != k.shape[1] or q.shape[3] != k.shape[3]:
        raise ValueError(
            f"{op}: q {tuple(q.shape)} is inconsistent with k/v {tuple(k.shape)} "
            "(batch, heads, dim_head must agree)"
        )
    if not isinstance(scale, (int, float)) or not -math.inf < scale < math.inf:
        raise ValueError(f"{op}: scale must be a finite number")


def _bhnd_abstract_eval(
    q_shape: tuple[int, ...],
    x_dtype: DType,
) -> tuple[tuple[tuple[int, ...], DType], tuple[tuple[int, ...], DType]]:
    """
    Compute attn_sdpa / attn_lse_reduce output shapes and dtypes.

    Parameters
    ----------
    q_shape : tuple of int
        Query shape ``(B, H, S, D)``.
    x_dtype : DType
        Input dtype.

    Returns
    -------
    tuple
        ``((B, H, S, D), x_dtype)`` for ``out`` and ``((B, H, S), FLOAT32)``
        for the LSE.
    """
    return ((tuple(q_shape), x_dtype), (tuple(q_shape[:3]), DType.FLOAT32))


def _bhnd_validate(op: str, q: ArraySpec, k: ArraySpec, v: ArraySpec, scale: float) -> None:
    """
    Validate attn_sdpa / attn_lse_reduce arguments.

    Parameters
    ----------
    op : str
        Op name for error messages.
    q : ArraySpec
        Queries, shape ``(B, H, S, D)``; only the innermost dim must be
        contiguous.
    k : ArraySpec
        Keys, shape ``(B, H, N, D)``.
    v : ArraySpec
        Values, shape ``(B, H, N, D)``.
    scale : float
        Finite attention scale.

    Raises
    ------
    TypeError
        If a dtype is unsupported or mismatched.
    ValueError
        If shapes, devices, strides, or ``scale`` are invalid.
    """
    _validate_qkv(op, q, k, v, scale, heads_dim=1)
    for name_, view in (("q", q), ("k", k), ("v", v)):
        strides = view.strides
        if strides is not None and strides[3] != 1:
            raise ValueError(f"{op}: {name_}'s innermost dim must be contiguous")


def _lse_reduce_validate(q: ArraySpec, k: ArraySpec, v: ArraySpec, scale: float) -> None:
    """
    Validate attn_lse_reduce arguments.

    Parameters
    ----------
    q : ArraySpec
        Queries, shape ``(B, H, S, D)``; only the innermost dim must be
        contiguous.
    k : ArraySpec
        Keys, shape ``(B, H, N, D)``.
    v : ArraySpec
        Values, shape ``(B, H, N, D)``.
    scale : float
        Finite attention scale.

    Raises
    ------
    TypeError
        If a dtype is unsupported or mismatched.
    ValueError
        If shapes, devices, strides, or ``scale`` are invalid.
    """
    _bhnd_validate("attn_lse_reduce", q, k, v, scale)


def _lse_reduce_workspace_bytes(
    batch: int, n_kv: int, heads: int, n_q: int, dim_head: int, device: int = -1
) -> int:
    """
    Query the backend workspace requirement for attn_lse_reduce.

    Parameters
    ----------
    batch : int
        Batch size.
    n_kv : int
        Key/value tokens.
    heads : int
        Number of attention heads.
    n_q : int
        Query rows per head.
    dim_head : int
        Feature dimension per head.
    device : int
        CUDA device ordinal (-1 = current).

    Returns
    -------
    int
        Required workspace size in bytes.
    """
    from physicsnemo_ops import _C

    return int(_C.attn_lse_reduce_workspace_size(batch, n_kv, heads, n_q, dim_head, device))


ATTN_LSE_REDUCE = register(
    OpDef(
        name="attn_lse_reduce",
        data_dtypes=_FLOATS,
        index_dtypes=(),
        abstract_eval=_bhnd_abstract_eval,
        validate=_lse_reduce_validate,
        workspace_bytes=_lse_reduce_workspace_bytes,
        notes=__doc__ or "",
    )
)


def _attn_sdpa_validate(q: ArraySpec, k: ArraySpec, v: ArraySpec, scale: float) -> None:
    """
    Validate attn_sdpa arguments (same contract as attn_lse_reduce).

    Parameters
    ----------
    q : ArraySpec
        Queries, shape ``(B, H, Nq, D)``; only the innermost dim must be
        contiguous.
    k : ArraySpec
        Keys, shape ``(B, H, Nkv, D)``.
    v : ArraySpec
        Values, shape ``(B, H, Nkv, D)``.
    scale : float
        Finite attention scale.

    Raises
    ------
    TypeError
        If a dtype is unsupported or mismatched.
    ValueError
        If shapes, devices, strides, or ``scale`` are invalid.
    """
    _bhnd_validate("attn_sdpa", q, k, v, scale)


ATTN_SDPA = register(
    OpDef(
        name="attn_sdpa",
        data_dtypes=_FLOATS,
        index_dtypes=(),
        abstract_eval=_bhnd_abstract_eval,
        validate=_attn_sdpa_validate,
        workspace_bytes=None,
        notes=__doc__ or "",
    )
)


def _attn_apply_abstract_eval(
    kq_shape: tuple[int, ...],
    x_dtype: DType,
    return_lse: bool = False,
) -> Any:
    """
    Compute the attn_apply output shape and dtype.

    Parameters
    ----------
    kq_shape : tuple of int
        Query shape ``(B, N, H, D)``.
    x_dtype : DType
        Input dtype.
    return_lse : bool, optional
        Also describe the per-token LSE that implementations keep for the
        backward.

    Returns
    -------
    tuple
        ``((B, N, H, D), x_dtype)``; with ``return_lse``, that pair and
        ``((B, H, N), FLOAT32)``.
    """
    out = (tuple(kq_shape), x_dtype)
    if not return_lse:
        return out
    batch, n, heads, _ = kq_shape
    return (out, ((batch, heads, n), DType.FLOAT32))


def _attn_apply_validate(
    kq: ArraySpec,
    keys: ArraySpec,
    values: ArraySpec,
    scale: float,
    key_bias: ArraySpec | None = None,
) -> None:
    """
    Validate attn_apply arguments.

    Parameters
    ----------
    kq : ArraySpec
        Token-major queries, shape ``(B, N, H, D)``; only the innermost dim
        must be contiguous.
    keys : ArraySpec
        Keys, shape ``(B, H, S, D)``, contiguous.
    values : ArraySpec
        Values, shape ``(B, H, S, D)``, contiguous.
    scale : float
        Finite attention scale.
    key_bias : ArraySpec or None, optional
        Additive logit bias per key, shape ``(B or 1, H, S)``, on the device
        of ``kq``. Its dtype need not match ``kq``.

    Raises
    ------
    TypeError
        If a dtype is unsupported or mismatched.
    ValueError
        If shapes, devices, strides, or ``scale`` are invalid.
    """
    op = "attn_apply"
    _validate_qkv(op, kq, keys, values, scale, heads_dim=2)
    strides = kq.strides
    if strides is not None and strides[3] != 1:
        raise ValueError(f"{op}: kq's innermost dim must be contiguous")
    if not keys.is_c_contiguous() or not values.is_c_contiguous():
        raise ValueError(f"{op}: keys and values must be C-contiguous")
    if key_bias is None:
        return
    if key_bias.ndim != 3 or tuple(key_bias.shape[1:]) != (kq.shape[2], keys.shape[2]):
        raise ValueError(f"{op}: key_bias must be (B or 1, H, S)")
    if key_bias.shape[0] not in (1, kq.shape[0]):
        raise ValueError(f"{op}: key_bias batch must be 1 or B")
    if not same_device(kq, key_bias):
        raise ValueError(f"{op}: key_bias must be on the device of kq")


def _apply_workspace_bytes(batch: int, n: int, heads: int) -> int:
    """
    Query the backend workspace requirement for attn_apply.

    Parameters
    ----------
    batch, n, heads : int
        Batch size, token count and head count.

    Returns
    -------
    int
        Required workspace size in bytes (shape-only).
    """
    from physicsnemo_ops import _C

    return int(_C.attn_apply_workspace_size(batch, n, heads))


ATTN_APPLY = register(
    OpDef(
        name="attn_apply",
        data_dtypes=_FLOATS,
        index_dtypes=(),
        abstract_eval=_attn_apply_abstract_eval,
        validate=_attn_apply_validate,
        workspace_bytes=_apply_workspace_bytes,
        notes=__doc__ or "",
    )
)
