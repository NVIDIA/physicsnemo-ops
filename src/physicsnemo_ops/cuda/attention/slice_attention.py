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
Generic CUDA-array attention ops.

``attn_sdpa``, ``attn_lse_reduce``, ``attn_apply`` and
``slice_attn_softmax_reduce``.

fp32 precision: ``precision=`` (``allow_tf32=`` alias) wins; otherwise the
``PNO_ATTN_ROUTE`` override; otherwise ``"tf32"`` (``CUPY_TF32`` is ignored).
"""

from __future__ import annotations

from typing import Any

from physicsnemo_ops import _C, _backend
from physicsnemo_ops._core import (
    allocate_like,
    allocate_workspace_like,
    as_device_view,
    resolve_stream,
)
from physicsnemo_ops._core.precision import (
    PRECISION_CODE,
    PrecisionName,
    resolve_precision,
)
from physicsnemo_ops.ops.attention import backend_serves


def _resolve(op: str, route_op: str, precision: Any, allow_tf32: Any) -> int:
    """
    Resolve a call's fp32 precision to the binding code.

    Parameters
    ----------
    op : str
        Public op name (error messages).
    route_op : str
        Route-table op name.
    precision : str or None
        Per-call ``precision=``.
    allow_tf32 : bool or None
        Per-call alias.

    Returns
    -------
    int
        Precision code passed to the backend.
    """
    return PRECISION_CODE[resolve_precision(op, route_op, precision, allow_tf32)]


def slice_attn_softmax_reduce(
    logits: Any,
    fx: Any,
    bias: Any = None,
    *,
    scale: Any = None,
    return_weights: bool = False,
    precision: PrecisionName | None = None,
    allow_tf32: bool | None = None,
    stream: int | None = None,
) -> tuple[Any, ...]:
    """
    Slice encode from slice logits: weigh every token per slice, sum over tokens.

    ``w = softmax_S(logits * scale + bias)``, ``token_partial = sum_n w * fx``
    and ``norm_partial = sum_n w``. Both sums are UNNORMALIZED: divide them
    to get the slice tokens, ``token_partial / (norm_partial + eps)[..., None]``.
    They are sums over tokens, so the partials of separate sets of tokens
    add up. Use it when the model computes the slice logits itself.

    Parameters
    ----------
    logits : array-like (CUDA)
        Pre-softmax slice logits, shape (B, N, H, S), temperature folded.
        May be a strided token view (only the innermost two dims must be
        contiguous).
    fx : array-like (CUDA)
        Projected features, shape (B, N, H, D), logits' dtype; same striding
        freedom as ``logits``.
    bias : array-like (CUDA), optional
        Slice-projection bias, shape (H, S), added to logits before the
        softmax.
    scale : array-like (CUDA), optional
        Per-head multiplier of the logits, ``H`` elements in any shape. A
        call with a scale runs through the torch frontend.
    return_weights : bool, optional
        Also return the softmax weights (B, N, H, S) in the input dtype.
        With them, the decode side is ``out = w @ (out_tok . w_out)``.
    precision : {"ieee", "tf32x3", "tf32"} or None, optional
        fp32 class: ``"tf32"`` allows TF32 tensor cores (~1e-4 class);
        ``"ieee"`` / ``"tf32x3"`` run the exact path. None follows the
        ``PNO_ATTN_ROUTE`` override, else ``"tf32"``. Other dtypes are
        unaffected.
    allow_tf32 : bool or None, optional
        Alias: True -> ``"tf32"``, False -> ``"ieee"``; conflicting with
        ``precision`` raises ValueError.
    stream : int, optional
        Raw cudaStream_t handle. Defaults to the producing provider's current
        stream.

    Returns
    -------
    token_partial : array-like (CUDA)
        Unnormalized ``sum_n w * fx``, shape (B, H, S, D), float32 (float64
        for float64 inputs).
    norm_partial : array-like (CUDA)
        ``sum_n w``, shape (B, H, S), same dtype as ``token_partial``.
    weights : array-like (CUDA)
        Only when ``return_weights=True``.

    Notes
    -----
    Deterministic.
    """
    from physicsnemo_ops.ops.slice_attention import SLICE_ATTN_SOFTMAX_REDUCE

    prec = _resolve("slice_attn_softmax_reduce", "slice_reduce", precision, allow_tf32)
    launch_stream = stream if stream is not None else resolve_stream(logits)
    logits_view = as_device_view(logits, launch_stream)
    fx_view = as_device_view(fx, launch_stream)
    bias_view = as_device_view(bias, launch_stream) if bias is not None else None
    scale_view = as_device_view(scale, launch_stream) if scale is not None else None
    SLICE_ATTN_SOFTMAX_REDUCE.validate(logits_view, fx_view, bias_view, scale_view)
    if scale is not None or not _backend.enabled():
        from physicsnemo_ops import torch as pno_torch

        from .. import _via_torch

        return _via_torch.call(  # type: ignore[no-any-return]
            lambda lg, f, b, sc: pno_torch.slice_attn_softmax_reduce(
                lg,
                f,
                b,
                scale=sc,
                return_weights=return_weights,
                precision=precision,
                allow_tf32=allow_tf32,
            ),
            (logits, fx, bias, scale),
            stream=launch_stream,
        )

    token_spec, norm_spec, weights_spec = SLICE_ATTN_SOFTMAX_REDUCE.abstract_eval(
        logits_view.shape, fx_view.shape, logits_view.dtype, return_weights=True
    )
    token_partial = allocate_like(logits, *token_spec)
    norm_partial = allocate_like(logits, *norm_spec)
    token_view = as_device_view(token_partial, launch_stream)
    norm_view = as_device_view(norm_partial, launch_stream)

    batch, n_tokens, heads, slices = logits_view.shape
    dim_head = fx_view.shape[3]
    weights = None
    weights_view = None
    if return_weights:
        weights = allocate_like(logits, *weights_spec)
        weights_view = as_device_view(weights, launch_stream)
    workspace_size = SLICE_ATTN_SOFTMAX_REDUCE.workspace_bytes
    if workspace_size is None:
        raise RuntimeError("the backend workspace query is unavailable")
    workspace_bytes = workspace_size(
        batch, n_tokens, heads, slices, dim_head, logits_view.dtype, logits_view.device_id
    )
    workspace = allocate_workspace_like(logits, workspace_bytes)
    workspace_view = as_device_view(workspace, launch_stream)

    logits_strides = logits_view.strides
    fx_strides = fx_view.strides
    _C.slice_attn_softmax_reduce_fwd(
        token_view.ptr,
        norm_view.ptr,
        logits_view.ptr,
        fx_view.ptr,
        batch,
        n_tokens,
        heads,
        slices,
        dim_head,
        int(logits_view.dtype),
        workspace_view.ptr if workspace_bytes else 0,
        workspace_bytes,
        launch_stream,
        logits_strides[1] if logits_strides is not None else -1,
        logits_strides[0] if logits_strides is not None else -1,
        fx_strides[1] if fx_strides is not None else -1,
        fx_strides[0] if fx_strides is not None else -1,
        bias_view.ptr if bias_view is not None else 0,
        weights_view.ptr if weights_view is not None else 0,
        logits_strides[2] if logits_strides is not None else -1,
        fx_strides[2] if fx_strides is not None else -1,
        logits_view.device_id,
        precision=prec,
    )
    if return_weights:
        return token_partial, norm_partial, weights
    return token_partial, norm_partial


def attn_lse_reduce(
    q: Any,
    k: Any,
    v: Any,
    *,
    scale: float | None = None,
    return_lse: bool = False,
    precision: PrecisionName | None = None,
    allow_tf32: bool | None = None,
    stream: int | None = None,
) -> Any | tuple[Any, Any]:
    """
    Attention that pools many tokens into a few query rows.

    The same math and arguments as ``attn_sdpa``. Use it when there are few
    queries and many keys and values: each query row becomes a weighted pool
    of all the tokens (the first step of FLARE).

    Parameters
    ----------
    q : array-like (CUDA)
        Queries, shape (B, H, S, D), float16/bfloat16/float32. Strided views
        allowed; the batch stride may be 0 (replicated global queries).
    k : array-like (CUDA)
        Keys, shape (B, H, N, D), q's dtype; strided views allowed (e.g. a
        permuted token-major projection).
    v : array-like (CUDA)
        Values, shape (B, H, N, D), q's dtype; same striding freedom.
    scale : float, optional
        Attention scale; defaults to ``1 / sqrt(D)``.
    return_lse : bool, optional
        Also return the fp32 log-sum-exp (B, H, S) per query row. Results
        over disjoint key sets combine as
        ``out_g = sum_i out_i * exp(lse_i - logsumexp_i(lse_i))``.
    precision : {"ieee", "tf32x3", "tf32"} or None, optional
        fp32 class: ``"tf32"`` allows TF32 tensor cores (~1e-4 class);
        ``"ieee"`` / ``"tf32x3"`` run the exact path. None follows the
        ``PNO_ATTN_ROUTE`` override, else ``"tf32"``. Other dtypes are
        unaffected.
    allow_tf32 : bool or None, optional
        Alias: True -> ``"tf32"``, False -> ``"ieee"``; conflicting with
        ``precision`` raises ValueError.
    stream : int, optional
        Raw cudaStream_t handle. Defaults to the producing provider's
        current stream.

    Returns
    -------
    array-like (CUDA) or tuple
        ``out`` (B, H, S, D) in q's dtype, or ``(out, lse)`` when
        ``return_lse=True``. ``N == 0`` yields zeros and ``-inf`` LSE.

    Notes
    -----
    Deterministic.
    """
    from physicsnemo_ops.ops.attention import ATTN_LSE_REDUCE

    prec = _resolve("attn_lse_reduce", "lse_reduce", precision, allow_tf32)
    launch_stream = stream if stream is not None else resolve_stream(k)
    q_view = as_device_view(q, launch_stream)
    k_view = as_device_view(k, launch_stream)
    v_view = as_device_view(v, launch_stream)
    if scale is None:
        scale = float(q_view.shape[3]) ** -0.5
    scale = float(scale)
    ATTN_LSE_REDUCE.validate(q_view, k_view, v_view, scale)
    if not (_backend.enabled() and backend_serves(q_view.dtype, True)):
        from physicsnemo_ops import torch as pno_torch

        from .. import _via_torch

        return _via_torch.call(
            lambda *a: pno_torch.attn_lse_reduce(
                *a, scale=scale, return_lse=return_lse, precision=precision, allow_tf32=allow_tf32
            ),
            (q, k, v),
            stream=launch_stream,
        )

    out_spec, lse_spec = ATTN_LSE_REDUCE.abstract_eval(q_view.shape, q_view.dtype)
    out = allocate_like(k, *out_spec)
    out_view = as_device_view(out, launch_stream)
    lse = None
    lse_view = None
    if return_lse:
        lse = allocate_like(k, *lse_spec)
        lse_view = as_device_view(lse, launch_stream)

    batch, heads, n_q, dim_head = q_view.shape
    n_kv = k_view.shape[2]
    workspace_size = ATTN_LSE_REDUCE.workspace_bytes
    if workspace_size is None:
        raise RuntimeError("the backend workspace query is unavailable")
    workspace_bytes = workspace_size(batch, n_kv, heads, n_q, dim_head, k_view.device_id)
    workspace = allocate_workspace_like(k, workspace_bytes)
    workspace_view = as_device_view(workspace, launch_stream)

    def st(view: Any, idx: int) -> int:
        """
        Stride of ``view`` along ``idx`` for the binding.

        Parameters
        ----------
        view : DeviceArrayView
            The operand view.
        idx : int
            Dimension index.

        Returns
        -------
        int
            The stride in elements, or -1 asking the binding to compute the
            contiguous stride (a genuine 0 — replicated batch — passes
            through untouched).
        """
        return view.strides[idx] if view.strides is not None else -1

    _C.attn_lse_reduce_fwd(
        out_view.ptr,
        lse_view.ptr if lse_view is not None else 0,
        q_view.ptr,
        k_view.ptr,
        v_view.ptr,
        batch,
        heads,
        n_q,
        n_kv,
        dim_head,
        float(scale),
        int(q_view.dtype),
        workspace_view.ptr if workspace_bytes else 0,
        workspace_bytes,
        launch_stream,
        st(q_view, 0),
        st(q_view, 1),
        st(q_view, 2),
        st(k_view, 0),
        st(k_view, 1),
        st(k_view, 2),
        st(v_view, 0),
        st(v_view, 1),
        st(v_view, 2),
        k_view.device_id,
        precision=prec,
    )
    if return_lse:
        return out, lse
    return out


def attn_sdpa(
    q: Any,
    k: Any,
    v: Any,
    *,
    scale: float | None = None,
    return_lse: bool = False,
    precision: PrecisionName | None = None,
    allow_tf32: bool | None = None,
    stream: int | None = None,
) -> Any | tuple[Any, Any]:
    """
    Scaled dot-product attention: every query attends over every key.

    ``out[b, h, i] = softmax_j(q[b, h, i] . k[b, h, j] * scale) @ v[b, h, j]``.
    No mask, dropout or causal option. Use it for attention among a set of
    tokens of moderate size, such as slice tokens.

    Parameters
    ----------
    q : array-like (CUDA)
        Queries, shape (B, H, Nq, D), float16/bfloat16/float32. Strided
        views allowed; the batch stride may be 0 (replicated).
    k : array-like (CUDA)
        Keys, shape (B, H, Nkv, D), q's dtype; strided views allowed.
    v : array-like (CUDA)
        Values, shape (B, H, Nkv, D), q's dtype; same striding freedom.
    scale : float, optional
        Attention scale; defaults to ``1 / sqrt(D)``.
    return_lse : bool, optional
        Also return the fp32 log-sum-exp (B, H, Nq) per query row.
    precision : {"ieee", "tf32x3", "tf32"} or None, optional
        fp32 class: ``"tf32"`` allows TF32 tensor cores (~1e-4 class);
        ``"ieee"`` / ``"tf32x3"`` run the exact path. None follows the
        ``PNO_ATTN_ROUTE`` override, else ``"tf32"``. Other dtypes are
        unaffected.
    allow_tf32 : bool or None, optional
        Alias: True -> ``"tf32"``, False -> ``"ieee"``; conflicting with
        ``precision`` raises ValueError.
    stream : int, optional
        Raw cudaStream_t handle. Defaults to the producing provider's
        current stream.

    Returns
    -------
    array-like (CUDA) or tuple
        ``out`` (B, H, Nq, D) in q's dtype, or ``(out, lse)`` when
        ``return_lse=True``. ``Nkv == 0`` yields zeros and ``-inf`` LSE.

    Notes
    -----
    Deterministic.
    """
    from physicsnemo_ops.ops.attention import ATTN_SDPA

    prec = _resolve("attn_sdpa", "sdpa", precision, allow_tf32)
    launch_stream = stream if stream is not None else resolve_stream(k)
    q_view = as_device_view(q, launch_stream)
    k_view = as_device_view(k, launch_stream)
    v_view = as_device_view(v, launch_stream)
    if scale is None:
        scale = float(q_view.shape[3]) ** -0.5
    scale = float(scale)
    ATTN_SDPA.validate(q_view, k_view, v_view, scale)
    if not (_backend.enabled() and backend_serves(q_view.dtype, True)):
        from physicsnemo_ops import torch as pno_torch

        from .. import _via_torch

        return _via_torch.call(
            lambda *a: pno_torch.attn_sdpa(
                *a, scale=scale, return_lse=return_lse, precision=precision, allow_tf32=allow_tf32
            ),
            (q, k, v),
            stream=launch_stream,
        )

    out_spec, lse_spec = ATTN_SDPA.abstract_eval(q_view.shape, q_view.dtype)
    out = allocate_like(k, *out_spec)
    out_view = as_device_view(out, launch_stream)
    lse = None
    lse_view = None
    if return_lse:
        lse = allocate_like(k, *lse_spec)
        lse_view = as_device_view(lse, launch_stream)

    batch, heads, n_q, dim_head = q_view.shape
    n_kv = k_view.shape[2]

    def st(view: Any, idx: int) -> int:
        """
        Stride of ``view`` along ``idx`` for the binding.

        Parameters
        ----------
        view : DeviceArrayView
            The operand view.
        idx : int
            Dimension index.

        Returns
        -------
        int
            The stride in elements, or -1 asking the binding to compute the
            contiguous stride (a genuine 0 — replicated batch — passes
            through untouched).
        """
        return view.strides[idx] if view.strides is not None else -1

    _C.attn_sdpa_fwd(
        out_view.ptr,
        lse_view.ptr if lse_view is not None else 0,
        q_view.ptr,
        k_view.ptr,
        v_view.ptr,
        batch,
        heads,
        n_q,
        n_kv,
        dim_head,
        float(scale),
        int(q_view.dtype),
        launch_stream,
        st(q_view, 0),
        st(q_view, 1),
        st(q_view, 2),
        st(k_view, 0),
        st(k_view, 1),
        st(k_view, 2),
        st(v_view, 0),
        st(v_view, 1),
        st(v_view, 2),
        k_view.device_id,
        precision=prec,
    )
    if return_lse:
        return out, lse
    return out


def attn_apply(
    kq: Any,
    keys: Any,
    values: Any,
    *,
    scale: float | None = None,
    precision: PrecisionName | None = None,
    allow_tf32: bool | None = None,
    key_bias: Any = None,
    stream: int | None = None,
) -> Any:
    """
    Attention of every token over a small set of keys.

    ``out[b, n, h] = softmax_s(kq[b, n, h] . keys[b, h, s] * scale +
    key_bias[b, h, s]) @ values[b, h, s]``. The queries are token-major,
    ``(B, N, H, D)``; the keys and values are a small set per head. Use it to
    hand a few tokens back to many: the second step of FLARE and, with
    ``key_bias``, the slice decode of physics attention.

    Parameters
    ----------
    kq : array-like (CUDA)
        Token-major queries, shape (B, N, H, D), float16/bfloat16/float32;
        strided views allowed (innermost D contiguous).
    keys : array-like (CUDA)
        Keys, shape (B, H, S, D), kq's dtype, contiguous.
    values : array-like (CUDA)
        Values, shape (B, H, S, D), kq's dtype, contiguous.
    scale : float, optional
        Attention scale; defaults to ``1 / sqrt(D)``.
    precision : {"ieee", "tf32x3", "tf32"} or None, optional
        fp32 class: ``"tf32"`` allows TF32 tensor cores (~1e-4 class);
        ``"ieee"`` / ``"tf32x3"`` run the exact path. None follows the
        ``PNO_ATTN_ROUTE`` override, else ``"tf32"``. Other dtypes are
        unaffected.
    allow_tf32 : bool or None, optional
        Alias: True -> ``"tf32"``, False -> ``"ieee"``; conflicting with
        ``precision`` raises ValueError.
    key_bias : array-like (CUDA), optional
        Additive logit bias per key, shape (B or 1, H, S):
        ``softmax_s(kq . keys * scale + key_bias)``. A call with a bias runs
        through the torch frontend.
    stream : int, optional
        Raw cudaStream_t handle. Defaults to the producing provider's
        current stream.

    Returns
    -------
    array-like (CUDA)
        ``out`` (B, N, H, D) in kq's dtype.

    Notes
    -----
    Deterministic.
    """
    from physicsnemo_ops.ops.attention import ATTN_APPLY

    prec = _resolve("attn_apply", "apply", precision, allow_tf32)
    launch_stream = stream if stream is not None else resolve_stream(keys)
    kq_view = as_device_view(kq, launch_stream)
    keys_view = as_device_view(keys, launch_stream)
    values_view = as_device_view(values, launch_stream)
    if scale is None:
        scale = float(kq_view.shape[3]) ** -0.5
    bias_view = as_device_view(key_bias, launch_stream) if key_bias is not None else None
    scale = float(scale)
    ATTN_APPLY.validate(kq_view, keys_view, values_view, scale, key_bias=bias_view)
    served = _backend.enabled() and backend_serves(kq_view.dtype, True)
    if key_bias is not None or not served:
        from physicsnemo_ops import torch as pno_torch

        from .. import _via_torch

        return _via_torch.call(
            lambda q_, k_, v_, b_: pno_torch.attn_apply(
                q_, k_, v_, scale=scale, precision=precision, allow_tf32=allow_tf32, key_bias=b_
            ),
            (kq, keys, values, key_bias),
            stream=launch_stream,
        )

    out_shape, out_dtype = ATTN_APPLY.abstract_eval(kq_view.shape, kq_view.dtype)
    out = allocate_like(keys, out_shape, out_dtype)
    out_view = as_device_view(out, launch_stream)

    batch, n_tokens, heads, dim_head = kq_view.shape
    workspace_size = ATTN_APPLY.workspace_bytes
    if workspace_size is None:
        raise RuntimeError("the backend workspace query is unavailable")
    workspace_bytes = workspace_size(batch, n_tokens, heads)
    workspace = allocate_workspace_like(keys, workspace_bytes)
    workspace_view = as_device_view(workspace, launch_stream)

    def st(view: Any, idx: int) -> int:
        """
        Stride of ``view`` along ``idx`` for the binding.

        Parameters
        ----------
        view : DeviceArrayView
            The operand view.
        idx : int
            Dimension index.

        Returns
        -------
        int
            The stride in elements, or -1 asking the binding to compute the
            contiguous stride.
        """
        return view.strides[idx] if view.strides is not None else -1

    _C.attn_apply_fwd(
        out_view.ptr,
        kq_view.ptr,
        keys_view.ptr,
        values_view.ptr,
        batch,
        n_tokens,
        heads,
        keys_view.shape[2],
        dim_head,
        float(scale),
        int(kq_view.dtype),
        launch_stream,
        st(kq_view, 0),
        st(kq_view, 1),
        st(kq_view, 2),
        device=keys_view.device_id,
        workspace=workspace_view.ptr if workspace_bytes else 0,
        workspace_bytes=workspace_bytes,
        precision=prec,
    )
    return out
