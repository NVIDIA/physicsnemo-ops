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
Torch custom-op frontend for the slice-attention softmax reduce.

``slice_attn_softmax_reduce`` computes PhysicsAttention's (Transolver's)
token-side softmax + normalization + slice aggregation deterministically:
``w = softmax_S(logits + bias)``, ``token_partial = sum_n w * fx`` and
``norm_partial = sum_n w`` (both fp32 and unnormalized: the caller divides).
The softmax weights come back as a third output, which the autograd rule
saves for the backward.

The backward, ``dfx = w @ dT``; ``g = fx . dT + dZ + dW``;
``dlogits = w * (g - sum_S w*g)``; ``dbias = sum_(b,n) dlogits``, runs on
the backend when it serves the call. Otherwise the composite backward
(traceable, double-differentiable) takes over, at the forward's resolved
``precision`` (explicit > ``PNO_ATTN_ROUTE`` override > ``"tf32"``) without
mutating torch's global flags.

Calls the backend does not serve (CPU, or without the backend) run the
native implementation, which computes the same quantities with torch math.
"""

from __future__ import annotations

from jaxtyping import Float

import torch
from physicsnemo_ops import _backend
from physicsnemo_ops._core.dispatch import Dispatch
from physicsnemo_ops._core.dtypes import DType
from physicsnemo_ops._core.precision import (
    PRECISION_CODE,
    PrecisionName,
    backward_policy,
    no_tensor_kernel,
)
from physicsnemo_ops.ops.slice_attention import SLICE_ATTN_SOFTMAX_REDUCE, acc_dtype

from .._dispatch import fresh_outputs, traced_call
from .._spec import dtype_code, spec, torch_dtype
from . import _CHUNK_ELEMS, _einsum, _resolve, _use_dispatcher

# The dtypes the backend serves here; the op itself also takes float64.
_TORCH_DTYPE_CODE = {
    torch.float16: DType.FLOAT16,
    torch.bfloat16: DType.BFLOAT16,
    torch.float32: DType.FLOAT32,
}


def _prep_bnhs(t: torch.Tensor) -> torch.Tensor:
    """
    Give a 4-D operand a layout whose innermost two dims are contiguous.

    Parameters
    ----------
    t : torch.Tensor
        Operand ``(B, N, H, S|D)``.

    Returns
    -------
    torch.Tensor
        ``t``, made contiguous unless its ``(H, S|D)`` tail is already
        contiguous and no batch/token dim is broadcast.
    """
    # Broadcast (stride-0) batch/token dims must be materialized.
    broadcast = (t.shape[0] > 1 and t.stride(0) == 0) or (t.shape[1] > 1 and t.stride(1) == 0)
    if not broadcast and t.stride(3) == 1 and t.stride(2) == t.shape[3]:
        return t
    return t.contiguous()


def _new_outputs(
    logits: torch.Tensor, fx: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Allocate the outputs the op definition describes.

    Parameters
    ----------
    logits : torch.Tensor
        Logits ``(B, N, H, S)`` (shape, dtype and device decide; a fake
        tensor is fine).
    fx : torch.Tensor
        Features ``(B, N, H, D)``.

    Returns
    -------
    tuple of torch.Tensor
        Uninitialized ``(token_partial, norm_partial, weights)`` on the
        device of ``logits``.
    """
    (token_shape, acc), (norm_shape, _), (weights_shape, _) = (
        SLICE_ATTN_SOFTMAX_REDUCE.abstract_eval(
            tuple(logits.shape), tuple(fx.shape), dtype_code(logits.dtype), return_weights=True
        )
    )
    return (
        logits.new_empty(token_shape, dtype=torch_dtype(acc)),
        logits.new_empty(norm_shape, dtype=torch_dtype(acc)),
        logits.new_empty(weights_shape),
    )


def _impl(
    logits: torch.Tensor,
    fx: torch.Tensor,
    bias: torch.Tensor | None,
    precision: str = "tf32",
    scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Call the backend reduce, always returning the weights.

    Parameters
    ----------
    logits : torch.Tensor
        Pre-softmax slice logits ``(B, N, H, S)``, temperature folded.
    fx : torch.Tensor
        Projected features ``(B, N, H, D)``, logits' dtype.
    bias : torch.Tensor or None
        Optional ``(H, S)`` bias added to logits before the softmax.
    precision : str, optional
        Resolved fp32 precision: ``"tf32"`` allows TF32 tensor cores;
        others run exact fp32. 16-bit is unaffected.
    scale : torch.Tensor or None, optional
        Contiguous float32 ``(H,)`` per-head logit multiplier; folded into
        the logits here when the backend does not take it.

    Returns
    -------
    tuple of torch.Tensor
        ``(token_partial, norm_partial, weights)`` — fp32 ``(B, H, S, D)``
        and ``(B, H, S)`` unnormalized partial sums, and the softmax
        weights ``(B, N, H, S)`` in the input dtype.
    """
    from physicsnemo_ops import _C

    if logits.dtype not in _TORCH_DTYPE_CODE:
        raise TypeError(
            f"slice_attn_softmax_reduce: the backend does not serve {logits.dtype} on CUDA"
        )
    logits = _prep_bnhs(logits)
    fx = _prep_bnhs(fx)
    if bias is not None:
        bias = bias.contiguous()
    batch, n_tokens, heads, slices = logits.shape
    dim_head = fx.shape[3]
    dev = logits.device
    token_partial, norm_partial, weights = _new_outputs(logits, fx)
    ws_bytes = int(
        _C.slice_attn_encode_workspace_size(
            batch,
            n_tokens,
            heads,
            slices,
            dim_head,
            int(_TORCH_DTYPE_CODE[logits.dtype]),
            dev.index,
        )
    )
    ws = torch.empty(max(ws_bytes, 1), dtype=torch.uint8, device=dev)

    def launch(lg: torch.Tensor, sc: torch.Tensor | None) -> None:
        """
        Call the backend forward on ``lg`` with an optional ``sc``.

        Parameters
        ----------
        lg : torch.Tensor
            Logits to reduce (possibly pre-scaled).
        sc : torch.Tensor or None
            Float32 ``(H,)`` scale passed to the backend, or None.
        """
        _C.slice_attn_softmax_reduce_fwd(
            token_partial.data_ptr(),
            norm_partial.data_ptr(),
            lg.data_ptr(),
            fx.data_ptr(),
            batch,
            n_tokens,
            heads,
            slices,
            dim_head,
            int(_TORCH_DTYPE_CODE[lg.dtype]),
            ws.data_ptr() if ws_bytes else 0,
            ws_bytes,
            torch.cuda.current_stream(dev).cuda_stream,
            lg.stride(1),
            lg.stride(0),
            fx.stride(1),
            fx.stride(0),
            bias.data_ptr() if bias is not None else 0,
            weights.data_ptr(),
            lg.stride(2),
            fx.stride(2),
            dev.index,
            precision=PRECISION_CODE[precision],
            scale=sc.data_ptr() if sc is not None else 0,
        )

    if scale is None:
        launch(logits, None)
        return token_partial, norm_partial, weights
    try:
        launch(logits, scale)
    except ValueError:
        # Fold the scale into the logits and run unscaled.
        scaled = (logits.float() * scale.view(1, 1, heads, 1)).to(logits.dtype)
        launch(scaled, None)
    return token_partial, norm_partial, weights


slice_reduce_impls = Dispatch("slice_attn_softmax_reduce")


@slice_reduce_impls.register(
    "backend",
    priority=30,
    supports=lambda logits, *_: (
        _backend.enabled() and logits.is_cuda and logits.dtype in _TORCH_DTYPE_CODE
    ),
    devices=("cuda",),
)
def _backend_run(logits, fx, bias, scale, precision="tf32"):
    """
    Run the backend reduce (argument order of the custom op).

    Parameters
    ----------
    logits, fx : torch.Tensor
        ``(B, N, H, S)`` logits and ``(B, N, H, D)`` features.
    bias, scale : torch.Tensor or None
        Optional ``(H, S)`` bias and float32 ``(H,)`` scale.
    precision : str, optional
        Resolved fp32 precision name.

    Returns
    -------
    tuple of torch.Tensor
        ``(token_partial, norm_partial, weights)``.
    """
    return _impl(logits, fx, bias, precision, scale)


@slice_reduce_impls.register("native", priority=10, inline=True)
def _native_run(logits, fx, bias, scale, precision="tf32"):
    """
    Compute the reduce with torch math (fp32 softmax and accumulation; f64 for f64).

    Parameters
    ----------
    logits, fx : torch.Tensor
        ``(B, N, H, S)`` logits and ``(B, N, H, D)`` features.
    bias, scale : torch.Tensor or None
        Optional ``(H, S)`` bias and float32 ``(H,)`` scale.
    precision : str, optional
        Resolved fp32 precision name (the token GEMM's).

    Returns
    -------
    tuple of torch.Tensor
        ``(token_partial, norm_partial, weights)``; the partials are float64
        for float64 inputs (float32 otherwise).
    """
    acc = torch_dtype(acc_dtype(dtype_code(logits.dtype)))  # f64 stays f64
    z = logits.to(acc)
    if scale is not None:
        z = z * scale.view(1, 1, -1, 1)
    if bias is not None:
        z = z + bias.to(acc)
    w = torch.softmax(z, dim=-1)
    weights = w.to(logits.dtype)
    token_partial = _einsum("bnhs,bnhd->bhsd", weights.to(acc), fx.to(acc), precision)
    return token_partial, w.sum(1), weights


@torch.library.custom_op(
    "physicsnemo_ops::slice_attn_softmax_reduce", mutates_args=(), device_types="cuda"
)
def _softmax_reduce_op(
    logits: torch.Tensor,
    fx: torch.Tensor,
    bias: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    precision: str = "tf32",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Run the softmax reduce (custom-op entry point).

    Parameters
    ----------
    logits : torch.Tensor
        Pre-softmax slice logits ``(B, N, H, S)``.
    fx : torch.Tensor
        Projected features ``(B, N, H, D)``.
    bias : torch.Tensor or None, optional
        Optional ``(H, S)`` pre-softmax bias.
    scale : torch.Tensor or None, optional
        Optional float32 ``(H,)`` per-head logit multiplier.
    precision : str, optional
        Resolved fp32 precision name (a trace-time constant).

    Returns
    -------
    tuple of torch.Tensor
        ``(token_partial, norm_partial, weights)``.
    """
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] = slice_reduce_impls(
        logits, fx, bias, scale, precision
    )
    return out


@_softmax_reduce_op.register_kernel("cpu")
def _(logits, fx, bias=None, scale=None, precision="tf32"):
    """CPU kernel: the dispatch table (native torch math)."""
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] = slice_reduce_impls(
        logits, fx, bias, scale, precision
    )
    return out


@_softmax_reduce_op.register_fake
def _(logits, fx, bias=None, scale=None, precision="tf32"):
    """Fake-tensor shape inference rule for torch.compile."""
    return _new_outputs(logits, fx)


def _setup_context(ctx, inputs, output) -> None:
    """
    Save the backward residuals (fx and the emitted weights).

    Parameters
    ----------
    ctx : torch.autograd.function.FunctionCtx
        Autograd context.
    inputs : tuple
        Forward inputs ``(logits, fx, bias, scale, precision)``.
    output : tuple
        Forward outputs ``(token_partial, norm_partial, weights)``.
    """
    logits, fx, bias, scale, precision = inputs
    _, _, weights = output
    # d_scale = sum dz * logits needs the logits themselves: the 16-bit
    # weights cannot recover logit differences below their resolution. Kept
    # only when the scale is trainable.
    need_ds = scale is not None and scale.requires_grad
    ctx.save_for_backward(fx, weights, scale, logits if need_ds else None)
    ctx.has_bias = bias is not None
    # 16-bit inputs: the backward runs at "tf32".
    ctx.precision = precision if fx.dtype is torch.float32 else "tf32"


def _backend_backward(
    fx, weights, d_token, d_norm, d_weights, need_bias, precision, scale=None, logits=None
):
    """
    Run the backend backward when it serves the call.

    Parameters
    ----------
    fx : torch.Tensor
        Saved projected features ``(B, N, H, D)``.
    weights : torch.Tensor
        Saved softmax weights ``(B, N, H, S)``.
    d_token : torch.Tensor
        Cotangent of ``token_partial`` (fp32).
    d_norm : torch.Tensor
        Cotangent of ``norm_partial`` (fp32).
    d_weights : torch.Tensor or None
        Cotangent of the ``weights`` output.
    need_bias : bool
        Whether ``d_bias`` is required.
    precision : str
        The backward's resolved precision.
    scale : torch.Tensor or None, optional
        The forward's float32 ``(H,)`` scale: multiplies ``d_logits``.
    logits : torch.Tensor or None, optional
        The forward's logits; given (with ``scale``), ``d_scale`` is
        computed.

    Returns
    -------
    tuple or None
        ``(d_logits, d_fx, d_bias, d_scale)`` (``d_bias`` / ``d_scale`` None
        when not needed), or None when the backend does not serve the call.
    """
    from physicsnemo_ops import _C

    if not _backend.enabled():
        return None
    if weights.dtype not in _TORCH_DTYPE_CODE:
        return None
    batch, n_tokens, heads, slices = weights.shape
    dim_head = fx.shape[3]
    dev = weights.device
    code = int(_TORCH_DTYPE_CODE[weights.dtype])
    ws_bytes = int(
        _C.slice_attn_softmax_reduce_bwd_workspace_size(
            batch, n_tokens, heads, slices, dim_head, code, dev.index, PRECISION_CODE[precision]
        )
    )
    if ws_bytes == 0:
        return None
    fx = _prep_bnhs(fx)
    weights = weights.contiguous()
    d_token = d_token.contiguous().float()
    d_norm = d_norm.contiguous().float()
    if d_weights is not None:
        d_weights = d_weights.contiguous().to(weights.dtype)
    d_logits = torch.empty_like(weights)
    d_fx = torch.empty(fx.shape, dtype=fx.dtype, device=dev)
    d_bias = torch.empty((heads, slices), dtype=weights.dtype, device=dev) if need_bias else None
    d_scale = None
    ds_args: dict[str, int] = {}
    if scale is not None and logits is not None:
        logits = _prep_bnhs(logits)
        d_scale = torch.empty((heads,), dtype=torch.float32, device=dev)
        ds_args = {
            "logits": logits.data_ptr(),
            "d_scale": d_scale.data_ptr(),
            "logits_ld": logits.stride(1),
            "logits_bs": logits.stride(0),
            "logits_hs": logits.stride(2),
        }
    ws = torch.empty(ws_bytes, dtype=torch.uint8, device=dev)
    _C.slice_attn_softmax_reduce_bwd(
        d_logits.data_ptr(),
        d_fx.data_ptr(),
        d_bias.data_ptr() if d_bias is not None else 0,
        fx.data_ptr(),
        weights.data_ptr(),
        d_token.data_ptr(),
        d_norm.data_ptr(),
        d_weights.data_ptr() if d_weights is not None else 0,
        batch,
        n_tokens,
        heads,
        slices,
        dim_head,
        code,
        fx.stride(1),
        fx.stride(0),
        fx.stride(2),
        ws.data_ptr(),
        ws_bytes,
        torch.cuda.current_stream(dev).cuda_stream,
        dev.index,
        PRECISION_CODE[precision],
        scale=scale.data_ptr() if scale is not None else 0,
        **ds_args,
    )
    return d_logits, d_fx, d_bias, d_scale


def _backward(ctx, d_token, d_norm, d_weights):
    """
    Backward from the saved softmax weights: backend, else composite.

    Parameters
    ----------
    ctx : torch.autograd.function.FunctionCtx
        Context populated by :func:`_setup_context`.
    d_token : torch.Tensor
        Cotangent of ``token_partial`` (fp32, ``(B, H, S, D)``).
    d_norm : torch.Tensor
        Cotangent of ``norm_partial`` (fp32, ``(B, H, S)``).
    d_weights : torch.Tensor or None
        Cotangent of the ``weights`` output.

    Returns
    -------
    tuple
        Gradients for ``(logits, fx, bias, scale, precision)``.
    """
    fx, weights, scale, logits = ctx.saved_tensors
    meta = (ctx.has_bias, ctx.precision)
    need_scale = scale is not None and ctx.needs_input_grad[3]
    if torch.is_grad_enabled():  # double backward: the differentiable composite
        precision, _ = backward_policy(
            "slice_reduce_bwd", fx.dtype is torch.float32, ctx.precision, fx.is_cuda
        )
        return _composite_backward(
            meta, fx, weights, d_token, d_norm, d_weights, scale, logits, precision
        )
    dlogits, dfx, dbias, dscale = _slice_reduce_bwd_op(
        fx,
        weights,
        d_token,
        d_norm,
        d_weights,
        scale,
        logits if need_scale else None,
        ctx.has_bias,
        ctx.precision,
    )
    return (
        dlogits,
        dfx,
        dbias if ctx.has_bias else None,
        dscale if need_scale else None,
        None,
    )


def _route_backward(
    fx, weights, d_token, d_norm, d_weights, scale, logits, has_bias, fwd_precision
):
    """
    Pick and run the backward: the backend where it serves, else the composite.

    Parameters
    ----------
    fx, weights : torch.Tensor
        Saved features and softmax weights.
    d_token, d_norm : torch.Tensor
        Cotangents of the partials.
    d_weights : torch.Tensor or None
        Cotangent of the weights output.
    scale, logits : torch.Tensor or None
        The forward's scale, and its logits when ``d_scale`` is needed.
    has_bias : bool
        Whether the forward had a bias.
    fwd_precision : str
        The forward's resolved precision.

    Returns
    -------
    tuple
        ``(dlogits, dfx, dbias, dscale)`` (None for absent terms).
    """
    precision, strict = backward_policy(
        "slice_reduce_bwd", fx.dtype is torch.float32, fwd_precision, fx.is_cuda
    )
    if fx.is_cuda:
        args = (fx, weights, d_token, d_norm, d_weights, has_bias, precision)
        fused = (
            _backend_backward(*args, scale=scale, logits=logits)
            if scale is not None
            else _backend_backward(*args)
        )
        if fused is not None:
            return fused
    if strict:
        raise no_tensor_kernel("slice_reduce_bwd")
    return _composite_backward(
        (has_bias, fwd_precision), fx, weights, d_token, d_norm, d_weights, scale, logits, precision
    )[:4]


@torch.library.custom_op("physicsnemo_ops::slice_attn_softmax_reduce_backward", mutates_args=())
def _slice_reduce_bwd_op(
    fx: torch.Tensor,
    weights: torch.Tensor,
    d_token: torch.Tensor,
    d_norm: torch.Tensor,
    d_weights: torch.Tensor | None,
    scale: torch.Tensor | None,
    logits: torch.Tensor | None,
    has_bias: bool,
    precision: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    First-order backward as one opaque op (compile keeps the backend path).

    Parameters
    ----------
    fx, weights : torch.Tensor
        Saved features and softmax weights.
    d_token, d_norm : torch.Tensor
        Cotangents of the partials.
    d_weights : torch.Tensor or None
        Cotangent of the weights output.
    scale, logits : torch.Tensor or None
        The forward's scale, and its logits when ``d_scale`` is needed.
    has_bias : bool
        Whether the forward had a bias.
    precision : str
        The forward's resolved precision.

    Returns
    -------
    tuple of torch.Tensor
        ``(dlogits, dfx, dbias, dscale)``; absent terms are empty tensors.
    """
    dlogits, dfx, dbias, dscale = _route_backward(
        fx,
        weights,
        d_token.contiguous(),
        d_norm.contiguous(),
        d_weights.contiguous() if d_weights is not None else None,
        scale,
        logits,
        has_bias,
        precision,
    )
    empty = weights.new_empty(0)
    dbias = dbias if dbias is not None else empty
    dscale = dscale if dscale is not None else empty.float()
    inputs = (fx, weights, d_token, d_norm, d_weights, scale, logits)
    dlogits, dfx, dbias, dscale = fresh_outputs((dlogits, dfx, dbias, dscale), inputs)
    return dlogits, dfx, dbias, dscale


@_slice_reduce_bwd_op.register_fake
def _(fx, weights, d_token, d_norm, d_weights, scale, logits, has_bias, precision):
    """Fake-tensor shape inference rule for the backward op."""
    heads, slices = weights.shape[2], weights.shape[3]
    return (
        weights.new_empty(weights.shape),
        fx.new_empty(fx.shape),
        weights.new_empty((heads, slices) if has_bias else (0,)),
        weights.new_empty((heads,) if logits is not None else (0,), dtype=torch.float32),
    )


def _composite_backward(
    meta, fx, weights, d_token, d_norm, d_weights, scale=None, logits=None, precision=None
):
    """
    Chunked composite backward from the saved softmax weights.

    Parameters
    ----------
    meta : tuple
        ``(has_bias, forward precision)``.
    fx : torch.Tensor
        Saved projected features.
    weights : torch.Tensor
        Saved softmax weights.
    d_token : torch.Tensor
        Cotangent of ``token_partial``.
    d_norm : torch.Tensor
        Cotangent of ``norm_partial``.
    d_weights : torch.Tensor or None
        Cotangent of the ``weights`` output.
    scale : torch.Tensor or None, optional
        The forward's float32 ``(H,)`` scale.
    logits : torch.Tensor or None, optional
        The forward's logits; given (with ``scale``), ``d_scale`` is
        computed.
    precision : str or None, optional
        The backward's precision; None uses the forward's.

    Returns
    -------
    tuple
        Gradients for ``(logits, fx, bias, scale, precision)``.
    """
    batch, n_tokens, heads, slices = weights.shape
    acc = d_token.dtype  # the partials' dtype: float32, or float64 for f64 inputs
    base = d_norm.to(acc)[:, None]  # (B, 1, H, S)
    dlogits = torch.empty_like(weights)
    dfx = torch.empty_like(fx)
    dbias = torch.zeros((heads, slices), dtype=acc, device=weights.device) if meta[0] else None
    dscale = (
        torch.zeros((heads,), dtype=torch.float32, device=weights.device)
        if scale is not None and logits is not None
        else None
    )
    sc = scale.view(1, 1, heads, 1) if scale is not None else None
    chunk = max(1024, min(n_tokens, _CHUNK_ELEMS // max(1, batch * heads * slices)))
    # Backward GEMMs at the resolved precision (no global flags).
    prec = meta[1] if precision is None else precision
    for t0 in range(0, n_tokens, chunk):
        t1 = min(n_tokens, t0 + chunk)
        w_c = weights[:, t0:t1].to(acc)
        g = _einsum("bnhd,bhsd->bnhs", fx[:, t0:t1].to(acc), d_token, prec)
        g += base
        if d_weights is not None:
            g += d_weights[:, t0:t1].to(acc)
        dfx[:, t0:t1] = _einsum("bnhs,bhsd->bnhd", w_c, d_token, prec).to(fx.dtype)
        # Out of place: a double backward differentiates through g.
        g = (g - (g * w_c).sum(-1, keepdim=True)) * w_c
        if dbias is not None:
            dbias += g.sum(dim=(0, 1))
        if dscale is not None:
            # Logits relative to slice 0: g from rounded weights does not sum
            # to zero over S, so a common row offset must cancel exactly.
            lg = logits[:, t0:t1].to(acc)
            dscale += (g * (lg - lg[..., :1])).sum(dim=(0, 1, 3))
        dlogits[:, t0:t1] = (g * sc if sc is not None else g).to(weights.dtype)
        del w_c, g
    dbias_out = dbias.to(weights.dtype) if dbias is not None else None
    return dlogits, dfx, dbias_out, dscale, None


_softmax_reduce_op.register_autograd(_backward, setup_context=_setup_context)


def slice_attn_softmax_reduce(
    logits: Float[torch.Tensor, "batch n_tokens heads slices"],
    fx: Float[torch.Tensor, "batch n_tokens heads dim"],
    bias: Float[torch.Tensor, "heads slices"] | None = None,
    *,
    scale: torch.Tensor | None = None,
    return_weights: bool = False,
    precision: PrecisionName | None = None,
    allow_tf32: bool | None = None,
):
    """
    Slice encode from slice logits: weigh every token per slice, sum over tokens.

    ``w = softmax_S(logits * scale + bias)``, ``token_partial = sum_n w * fx``
    and ``norm_partial = sum_n w``. Both sums are UNNORMALIZED: divide them
    to get the slice tokens, ``token_partial / (norm_partial + eps)[..., None]``.
    They are sums over tokens, so the partials of separate sets of tokens
    add up. Use it when the model computes the slice logits itself.

    Parameters
    ----------
    logits : Float[torch.Tensor, "batch n_tokens heads slices"]
        Pre-softmax slice logits: temperature already folded when ``scale``
        is None, the raw (unscaled) projection when it is given.
    fx : Float[torch.Tensor, "batch n_tokens heads dim"]
        Projected features, logits' dtype.
    bias : Float[torch.Tensor, "heads slices"] or None, optional
        In logits' dtype. Added after the scale and NOT scaled (so the
        projection can run without its own bias). A bias the temperature
        should divide belongs in ``logits`` (or pass ``bias * scale``).
    scale : torch.Tensor or None, optional
        Per-head logit multiplier with ``H`` elements in any shape (e.g.
        Transolver's ``1 / clamp(temperature)`` of shape ``(1, 1, H, 1)``),
        differentiable. When it requires grad, the logits are kept for the
        backward (``d_scale = sum dz * (logits - logits[..., :1])``).
    return_weights : bool, optional
        Also return the softmax weights ``(B, N, H, S)`` in the input dtype.
    precision : {"ieee", "tf32x3", "tf32"} or None, optional
        fp32 class. Forward: ``"tf32"`` uses TF32 tensor cores (~1e-4
        class); ``"ieee"`` / ``"tf32x3"`` run exact fp32. Backward:
        ``"ieee"`` runs exact fp32; the others may use tensor cores. None
        follows the ``PNO_ATTN_ROUTE`` override, else ``"tf32"`` (torch's
        TF32 flags are ignored). 16-bit inputs are unaffected.
    allow_tf32 : bool or None, optional
        Alias: True -> ``"tf32"``, False -> ``"ieee"``; conflicting with
        ``precision`` raises ValueError.

    Returns
    -------
    tuple
        ``(token_partial, norm_partial)`` or
        ``(token_partial, norm_partial, weights)``.

    Raises
    ------
    TypeError
        If the op definition rejects a dtype.
    ValueError
        If the op definition rejects a shape or device, or ``precision``
        and ``allow_tf32`` conflict.
    """
    prec = _resolve("slice_attn_softmax_reduce", "slice_reduce", precision, allow_tf32)
    SLICE_ATTN_SOFTMAX_REDUCE.validate(
        spec(logits),
        spec(fx),
        spec(bias) if bias is not None else None,
        spec(scale) if scale is not None else None,
    )
    if scale is not None:
        # float32, or float64 with float64 logits (which the backend never takes).
        acc = torch_dtype(acc_dtype(dtype_code(logits.dtype)))
        scale = scale.reshape(logits.shape[2]).to(acc).contiguous()
    args = (logits, fx, bias, scale, prec)
    if torch.compiler.is_compiling():
        token_partial, norm_partial, weights = traced_call(
            slice_reduce_impls, _softmax_reduce_op, *args
        )
    elif _use_dispatcher(logits, fx, bias, scale):
        token_partial, norm_partial, weights = _softmax_reduce_op(*args)
    else:
        token_partial, norm_partial, weights = slice_reduce_impls(*args)
    if return_weights:
        return token_partial, norm_partial, weights
    return token_partial, norm_partial
