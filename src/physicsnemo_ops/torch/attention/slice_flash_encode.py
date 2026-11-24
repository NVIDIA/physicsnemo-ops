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
Torch frontend of the slice flash encode (GeoTransolver's slice encode).

``l = (x_mid . w_slice^T + bias) * inv_tau[h]``, ``p = softmax_S(l)``,
``acc = sum_n p * fx_mid`` ``(B, H, S, D)`` and ``colsum = sum_n p``
``(B, H, S)``, both unnormalized (fp32; fp64 for fp64 inputs). It combines
the slice-logit product with ``slice_attn_softmax_reduce``'s softmax +
reduction.

Runs on the backend when it serves the call (results are then bitwise
run-to-run deterministic); otherwise the native implementation computes the
same quantities with torch math.
"""

from __future__ import annotations

from jaxtyping import Float

import torch
from physicsnemo_ops import _backend
from physicsnemo_ops._core.dispatch import Dispatch
from physicsnemo_ops.ops.slice_attention import acc_dtype
from physicsnemo_ops.ops.slice_flash_encode import SLICE_ATTN_FLASH_ENCODE

from .._dispatch import fresh_outputs, traced_call
from .._spec import dtype_code, spec, torch_dtype
from . import _use_dispatcher

_BF16 = torch.bfloat16


def _acc(dtype: torch.dtype) -> torch.dtype:
    """
    Return the accumulation dtype of an input dtype.

    Parameters
    ----------
    dtype : torch.dtype
        Input dtype.

    Returns
    -------
    torch.dtype
        Float64 for float64 inputs, else float32.
    """
    return torch_dtype(acc_dtype(dtype_code(dtype)))


def _new_outputs(
    x_mid: torch.Tensor, w_slice: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Allocate the outputs the op definition describes.

    Parameters
    ----------
    x_mid : torch.Tensor
        ``(B, N, H, D)`` operand (shape, dtype and device decide; a fake
        tensor is fine).
    w_slice : torch.Tensor
        ``(S, D)`` slice projection.

    Returns
    -------
    tuple of torch.Tensor
        Uninitialized ``(acc, colsum, lse)`` on the device of ``x_mid``.
    """
    specs = SLICE_ATTN_FLASH_ENCODE.abstract_eval(
        tuple(x_mid.shape), tuple(w_slice.shape), dtype_code(x_mid.dtype), return_lse=True
    )
    acc, colsum, lse = (x_mid.new_empty(shape, dtype=torch_dtype(dt)) for shape, dt in specs)
    return acc, colsum, lse


@torch.compiler.assume_constant_result
def _device_served(device: int) -> bool:
    """
    Report whether the backend serves the slice encode on a device.

    A constant while torch.compile traces (the ``supports`` check runs at
    trace time and cannot call into the extension).

    Parameters
    ----------
    device : int
        CUDA device index (-1: the current device).

    Returns
    -------
    bool
        The backend exposes the op and serves this device.
    """
    c = _backend.module()
    if not hasattr(c, "slice_flash_encode_device_ok"):
        return False
    return bool(c.slice_flash_encode_device_ok(device))


def _backend_supports(x_mid, fx_mid, w_slice, bias, inv_tau, _high_precision=True) -> bool:
    """
    Report whether a call's device and dtypes dispatch to the backend.

    Parameters
    ----------
    x_mid, fx_mid : torch.Tensor
        ``(B, N, H, D)`` operands.
    w_slice, bias : torch.Tensor
        ``(S, D)`` and ``(S,)`` slice projection.
    inv_tau : torch.Tensor
        ``(H,)`` inverse temperatures.
    _high_precision : bool, optional
        Backward precision switch (unused).

    Returns
    -------
    bool
        Whether the backend may serve the call; shapes are checked when the
        op runs.
    """
    return (
        _backend.enabled()
        and x_mid.is_cuda
        and x_mid.dtype == _BF16
        and fx_mid.dtype == _BF16
        and inv_tau.dtype == torch.float32
        and _device_served(-1 if x_mid.device.index is None else x_mid.device.index)
    )


def _backend_serves(x_mid, w_slice) -> bool:
    """
    Report whether the backend serves a call's shape (run time, real tensors).

    Parameters
    ----------
    x_mid : torch.Tensor
        ``(B, N, H, D)`` slice-logit features.
    w_slice : torch.Tensor
        ``(S, D)`` slice projection.

    Returns
    -------
    bool
        Whether the backend accepts the shape.
    """
    b, n, h, d = x_mid.shape
    dev = x_mid.device.index
    return bool(_backend.module().slice_flash_encode_eligible(b, n, h, w_slice.shape[0], d, dev))


def _stream(dev: torch.device) -> int:
    """
    Return the raw current CUDA stream of a device.

    Parameters
    ----------
    dev : torch.device
        CUDA device.

    Returns
    -------
    int
        The stream handle as an integer.
    """
    return torch.cuda.current_stream(dev).cuda_stream


flash_encode_impls = Dispatch("slice_attn_flash_encode")


@flash_encode_impls.register("native", priority=10, inline=True)
def _native_run(x_mid, fx_mid, w_slice, bias, inv_tau, high_precision=True):
    """
    Compute the encode with torch math (fp32 accumulation; fp64 for fp64).

    Parameters
    ----------
    x_mid, fx_mid : torch.Tensor
        ``(B, N, H, D)`` operands.
    w_slice, bias : torch.Tensor
        ``(S, D)`` and ``(S,)`` slice projection.
    inv_tau : torch.Tensor
        ``(H,)`` inverse temperatures.
    high_precision : bool, optional
        Backward precision switch (no effect here).

    Returns
    -------
    tuple of torch.Tensor
        ``(acc, colsum, lse)``: ``(B, H, S, D)``, ``(B, H, S)`` and the
        per-row log-sum-exp ``(B, H, N)``.
    """
    acc = _acc(x_mid.dtype)
    # The projection is used in x_mid's dtype, as the op definition says.
    w_slice, bias = w_slice.to(x_mid.dtype), bias.to(x_mid.dtype)
    z = torch.einsum("bnhd,sd->bnhs", x_mid.to(acc), w_slice.to(acc)) + bias.to(acc)
    logits = z * inv_tau.to(acc)[:, None]
    lse = torch.logsumexp(logits, dim=-1)
    p = torch.exp(logits - lse[..., None])
    out = torch.einsum("bnhs,bnhd->bhsd", p, fx_mid.to(acc))
    return out, p.sum(1), lse.transpose(1, 2).contiguous()


@flash_encode_impls.register("backend", priority=30, supports=_backend_supports, devices=("cuda",))
def _backend_run(x_mid, fx_mid, w_slice, bias, inv_tau, high_precision=True):
    """
    Run the backend forward, or the native path for shapes it does not serve.

    Parameters
    ----------
    x_mid, fx_mid : torch.Tensor
        ``(B, N, H, D)`` operands.
    w_slice, bias : torch.Tensor
        ``(S, D)`` and ``(S,)`` slice projection.
    inv_tau : torch.Tensor
        ``(H,)`` inverse temperatures.
    high_precision : bool, optional
        Backward precision switch (no effect here).

    Returns
    -------
    tuple of torch.Tensor
        ``(acc, colsum, lse)``, fp32.
    """
    if not _backend_serves(x_mid, w_slice):
        return _native_run(x_mid, fx_mid, w_slice, bias, inv_tau)
    c = _backend.module()
    w_slice, bias = w_slice.to(x_mid.dtype), bias.to(x_mid.dtype)
    x_mid, fx_mid, w_slice, bias, inv_tau = (
        t.contiguous() for t in (x_mid, fx_mid, w_slice, bias, inv_tau)
    )
    b, n, h, d = x_mid.shape
    s = w_slice.shape[0]
    dev = x_mid.device
    acc, colsum, lse = _new_outputs(x_mid, w_slice)
    ws = torch.empty(
        c.slice_flash_encode_workspace_size(b, n, h, s, d, False, dev.index),
        dtype=torch.uint8,
        device=dev,
    )
    c.slice_flash_encode_fwd(
        acc.data_ptr(), colsum.data_ptr(), lse.data_ptr(), x_mid.data_ptr(),
        fx_mid.data_ptr(), w_slice.data_ptr(), bias.data_ptr(), inv_tau.data_ptr(),
        b, n, h, s, d, ws.data_ptr(), ws.numel(), _stream(dev), dev.index,
    )  # fmt: skip
    return acc, colsum, lse


@torch.library.custom_op("physicsnemo_ops::slice_attn_flash_encode", mutates_args=())
def _flash_encode_op(
    x_mid: torch.Tensor,
    fx_mid: torch.Tensor,
    w_slice: torch.Tensor,
    bias: torch.Tensor,
    inv_tau: torch.Tensor,
    high_precision: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Run the encode (custom-op entry point, any device).

    Parameters
    ----------
    x_mid, fx_mid : torch.Tensor
        ``(B, N, H, D)`` operands.
    w_slice, bias : torch.Tensor
        ``(S, D)`` and ``(S,)`` slice projection, ``x_mid``'s dtype.
    inv_tau : torch.Tensor
        ``(H,)`` inverse temperatures in the accumulation dtype.
    high_precision : bool, optional
        Backward precision switch, kept for the backward.

    Returns
    -------
    tuple of torch.Tensor
        ``(acc, colsum, lse)``.
    """
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] = flash_encode_impls(
        x_mid, fx_mid, w_slice, bias, inv_tau, high_precision
    )
    return out


@_flash_encode_op.register_fake
def _(x_mid, fx_mid, w_slice, bias, inv_tau, high_precision=True):
    """Fake-tensor shape inference rule for torch.compile."""
    return _new_outputs(x_mid, w_slice)


def _composite_backward(x_mid, fx_mid, w_slice, bias, inv_tau, d_acc, d_colsum):
    """
    Differentiable torch-math backward (recomputes the weights).

    Parameters
    ----------
    x_mid, fx_mid : torch.Tensor
        Saved ``(B, N, H, D)`` operands.
    w_slice, bias : torch.Tensor
        Saved slice projection.
    inv_tau : torch.Tensor
        Saved inverse temperatures.
    d_acc, d_colsum : torch.Tensor
        Cotangents of ``acc`` and ``colsum``.

    Returns
    -------
    tuple of torch.Tensor
        ``(d_x_mid, d_fx_mid, d_w_slice, d_bias, d_inv_tau)``; the first two
        in the operands' dtype, the rest in the accumulation dtype.
    """
    # Materializes the (B, N, H, S) weights unchunked.
    acc = _acc(x_mid.dtype)
    # The forward used the projection in x_mid's dtype; its gradient is in acc.
    w_slice, bias = w_slice.to(x_mid.dtype), bias.to(x_mid.dtype)
    x, fx, w, it = x_mid.to(acc), fx_mid.to(acc), w_slice.to(acc), inv_tau.to(acc)
    z = torch.einsum("bnhd,sd->bnhs", x, w) + bias.to(acc)
    p = torch.softmax(z * it[:, None], dim=-1)
    d_acc = d_acc.to(acc)
    d_fx = torch.einsum("bnhs,bhsd->bnhd", p, d_acc)
    dp = torch.einsum("bnhd,bhsd->bnhs", fx, d_acc) + d_colsum.to(acc)[:, None]
    dl = p * (dp - (p * dp).sum(-1, keepdim=True))
    dz = dl * it[:, None]
    return (
        torch.einsum("bnhs,sd->bnhd", dz, w).to(x_mid.dtype),
        d_fx.to(fx_mid.dtype),
        torch.einsum("bnhs,bnhd->sd", dz, x),
        dz.sum((0, 1, 2)),
        (dl * z).sum((0, 1, 3)),
    )


def _backend_backward(x_mid, fx_mid, w_slice, bias, inv_tau, lse, d_acc, d_colsum, high_precision):
    """
    Run the backend backward.

    Parameters
    ----------
    x_mid, fx_mid : torch.Tensor
        Saved ``(B, N, H, D)`` operands.
    w_slice, bias : torch.Tensor
        Saved slice projection.
    inv_tau : torch.Tensor
        Saved inverse temperatures.
    lse : torch.Tensor
        The forward's ``(B, H, N)`` log-sum-exp.
    d_acc, d_colsum : torch.Tensor
        Float32 cotangents of ``acc`` and ``colsum``.
    high_precision : bool
        Backward precision switch (see ``slice_attn_flash_encode``).

    Returns
    -------
    tuple of torch.Tensor
        ``(d_x_mid, d_fx_mid, d_w_slice, d_bias, d_inv_tau)``; parameter
        gradients fp32.
    """
    c = _backend.module()
    w_slice, bias = w_slice.to(x_mid.dtype), bias.to(x_mid.dtype)
    x_mid, fx_mid, w_slice, bias, inv_tau, lse, d_acc, d_colsum = (
        t.contiguous() for t in (x_mid, fx_mid, w_slice, bias, inv_tau, lse, d_acc, d_colsum)
    )
    b, n, h, d = x_mid.shape
    s = w_slice.shape[0]
    dev = x_mid.device
    d_x = torch.empty_like(x_mid)
    d_fx = torch.empty_like(fx_mid)
    d_w = torch.empty((s, d), dtype=torch.float32, device=dev)
    d_b = torch.empty((s,), dtype=torch.float32, device=dev)
    d_it = torch.empty((h,), dtype=torch.float32, device=dev)
    ws = torch.empty(
        c.slice_flash_encode_workspace_size(b, n, h, s, d, True, dev.index),
        dtype=torch.uint8,
        device=dev,
    )
    c.slice_flash_encode_bwd(
        d_x.data_ptr(), d_fx.data_ptr(), d_w.data_ptr(), d_b.data_ptr(), d_it.data_ptr(),
        x_mid.data_ptr(), fx_mid.data_ptr(), w_slice.data_ptr(), bias.data_ptr(),
        inv_tau.data_ptr(), lse.data_ptr(), d_acc.data_ptr(), d_colsum.data_ptr(),
        b, n, h, s, d, ws.data_ptr(), ws.numel(), high_precision, _stream(dev), dev.index,
    )  # fmt: skip
    return d_x, d_fx, d_w, d_b, d_it


@torch.library.custom_op("physicsnemo_ops::slice_attn_flash_encode_backward", mutates_args=())
def _flash_encode_bwd_op(
    x_mid: torch.Tensor,
    fx_mid: torch.Tensor,
    w_slice: torch.Tensor,
    bias: torch.Tensor,
    inv_tau: torch.Tensor,
    lse: torch.Tensor,
    d_acc: torch.Tensor,
    d_colsum: torch.Tensor,
    high_precision: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    First-order backward as one opaque op (compile keeps the backend path).

    Parameters
    ----------
    x_mid, fx_mid : torch.Tensor
        Saved ``(B, N, H, D)`` operands.
    w_slice, bias : torch.Tensor
        Saved slice projection.
    inv_tau : torch.Tensor
        Saved inverse temperatures.
    lse : torch.Tensor
        The forward's ``(B, H, N)`` log-sum-exp.
    d_acc, d_colsum : torch.Tensor
        Cotangents of ``acc`` and ``colsum`` (accumulation dtype).
    high_precision : bool
        Backward precision switch (see ``slice_attn_flash_encode``).

    Returns
    -------
    tuple of torch.Tensor
        ``(d_x_mid, d_fx_mid, d_w_slice, d_bias, d_inv_tau)``; parameter
        gradients in the accumulation dtype.
    """
    inputs = (x_mid, fx_mid, w_slice, bias, inv_tau, lse, d_acc, d_colsum)
    if _backend_supports(x_mid, fx_mid, w_slice, bias, inv_tau) and _backend_serves(x_mid, w_slice):
        grads = _backend_backward(*inputs, high_precision)
    else:
        grads = _composite_backward(x_mid, fx_mid, w_slice, bias, inv_tau, d_acc, d_colsum)
    d_x, d_fx, d_w, d_b, d_it = fresh_outputs(grads, inputs)
    return d_x, d_fx, d_w, d_b, d_it


@_flash_encode_bwd_op.register_fake
def _(x_mid, fx_mid, w_slice, bias, inv_tau, lse, d_acc, d_colsum, high_precision):
    """Fake-tensor shape inference rule for the backward op."""
    acc = _acc(x_mid.dtype)
    return (
        x_mid.new_empty(x_mid.shape),
        fx_mid.new_empty(fx_mid.shape),
        w_slice.new_empty(w_slice.shape, dtype=acc),
        bias.new_empty(bias.shape, dtype=acc),
        inv_tau.new_empty(inv_tau.shape, dtype=acc),
    )


def _setup_context(ctx, inputs, output) -> None:
    """
    Save the operands and the LSE for the backward.

    Parameters
    ----------
    ctx : torch.autograd.function.FunctionCtx
        Autograd context.
    inputs : tuple
        Forward inputs ``(x_mid, fx_mid, w_slice, bias, inv_tau, high_precision)``.
    output : tuple
        Forward outputs ``(acc, colsum, lse)``.
    """
    *tensors, high_precision = inputs
    ctx.save_for_backward(*tensors, output[2])
    ctx.high_precision = high_precision


def _backward(ctx, d_acc, d_colsum, _d_lse):
    """
    Compute the operand gradients: the backward op, or the composite if differentiated.

    Parameters
    ----------
    ctx : torch.autograd.function.FunctionCtx
        Context populated by :func:`_setup_context`.
    d_acc, d_colsum : torch.Tensor
        Cotangents of ``acc`` and ``colsum``.
    _d_lse : torch.Tensor
        Cotangent of the LSE (a residual; ignored).

    Returns
    -------
    tuple
        Gradients for ``(x_mid, fx_mid, w_slice, bias, inv_tau, high_precision)``.
    """
    x_mid, fx_mid, w_slice, bias, inv_tau, lse = ctx.saved_tensors
    acc = _acc(x_mid.dtype)
    if torch.is_grad_enabled():  # double backward: the differentiable composite
        grads = _composite_backward(x_mid, fx_mid, w_slice, bias, inv_tau, d_acc, d_colsum)
    else:
        grads = _flash_encode_bwd_op(
            x_mid, fx_mid, w_slice, bias, inv_tau, lse,
            d_acc.to(acc), d_colsum.to(acc), ctx.high_precision,
        )  # fmt: skip
    d_x, d_fx, d_w, d_b, d_it = grads
    return d_x, d_fx, d_w.to(w_slice.dtype), d_b.to(bias.dtype), d_it.to(inv_tau.dtype), None


_flash_encode_op.register_autograd(_backward, setup_context=_setup_context)


def slice_attn_flash_encode(
    x_mid: Float[torch.Tensor, "batch n_tokens heads dim"],
    fx_mid: Float[torch.Tensor, "batch n_tokens heads dim"],
    w_slice: Float[torch.Tensor, "slices dim"],
    bias: Float[torch.Tensor, " slices"],
    inv_tau: torch.Tensor,
    *,
    high_precision: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Slice encode from the slice projection: the op computes the slice logits too.

    ``logits = (x_mid . w_slice^T + bias) * inv_tau[h]``, then as
    ``slice_attn_softmax_reduce``: ``p = softmax_S(logits)``,
    ``acc = sum_n p * fx_mid`` and ``colsum = sum_n p``. Both sums are
    UNNORMALIZED: divide them to get the slice tokens. Use it when the slice
    logits are one linear projection shared by the heads.

    Parameters
    ----------
    x_mid : Float[torch.Tensor, "batch n_tokens heads dim"]
        Slice-logit features.
    fx_mid : Float[torch.Tensor, "batch n_tokens heads dim"]
        Point features, ``x_mid``'s dtype.
    w_slice : Float[torch.Tensor, "slices dim"]
        Slice projection shared by the heads, cast to ``x_mid``'s dtype.
    bias : Float[torch.Tensor, " slices"]
        Slice bias, cast to ``x_mid``'s dtype; scaled by ``inv_tau`` like
        the projection.
    inv_tau : torch.Tensor
        Inverse temperatures with ``H`` elements in any shape, e.g.
        ``1 / tau.clamp(0.5, 5)``.
    high_precision : bool, optional
        Selects the higher-precision backward for the parameter gradients
        (default True).

    Returns
    -------
    tuple of torch.Tensor
        ``(acc, colsum)``: ``(B, H, S, D)`` and ``(B, H, S)``, fp32 (fp64
        for fp64 inputs).

    Raises
    ------
    TypeError
        If ``x_mid`` or ``fx_mid`` is not floating.
    ValueError
        On mismatched shapes or devices.
    """
    SLICE_ATTN_FLASH_ENCODE.validate(
        spec(x_mid), spec(fx_mid), spec(w_slice), spec(bias), spec(inv_tau)
    )
    args = (
        x_mid,
        fx_mid,
        w_slice,  # cast inside the op, so the parameter gradients keep their dtype
        bias,
        inv_tau.reshape(x_mid.shape[2]).to(_acc(x_mid.dtype)),
        high_precision,
    )
    if torch.compiler.is_compiling():
        acc, colsum, _ = traced_call(flash_encode_impls, _flash_encode_op, *args)
    elif _use_dispatcher(*args[:5]):
        acc, colsum, _ = _flash_encode_op(*args)
    else:
        acc, colsum, _ = flash_encode_impls(*args)
    return acc, colsum
