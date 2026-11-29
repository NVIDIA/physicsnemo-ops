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
Torch frontend for layer norm and RMS norm over the last axis.

An optional residual add comes first (the pre-norm block)::

    h = x + residual           (when given)
    out = (h - mean(h)) * rstd * weight + bias      layer norm
    out = h * rstd * weight                         RMS norm

The ``native`` implementation is torch math, inlined under ``torch.compile``
so Inductor fuses it with its neighbours (the residual add, the next layer's
epilogue); the ``backend`` implementation dispatches to the compiled backend.
"""

from __future__ import annotations

import torch
from physicsnemo_ops import _backend
from physicsnemo_ops._core.dispatch import Dispatch
from physicsnemo_ops.ops.layer_norm import LAYER_NORM, RMS_NORM, stat_dtype

from ._dispatch import call_op
from ._spec import dtype_code, spec, torch_dtype


def layer_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    *,
    eps: float = 1e-5,
    residual: torch.Tensor | None = None,
    return_residual: bool = False,
):
    """
    Layer norm over the last axis, with an optional residual add.

    ``h = x + residual``; ``out = (h - mean(h)) / sqrt(var(h) + eps) *
    weight + bias`` (biased variance, like ``torch.nn.LayerNorm``).

    Parameters
    ----------
    x : torch.Tensor
        ``[..., C]`` input.
    weight, bias : torch.Tensor or None, optional
        ``[C]`` affine parameters, x's dtype.
    eps : float, optional
        Variance epsilon.
    residual : torch.Tensor or None, optional
        Same shape and dtype as x; added to x before normalizing.
    return_residual : bool, optional
        Also return ``h = x + residual`` (the residual stream of a pre-norm
        block; ``x`` itself without a residual).

    Returns
    -------
    torch.Tensor or tuple
        ``out``, or ``(out, h)`` when ``return_residual``.

    Notes
    -----
    Differentiable in every tensor argument, to any order. Parameter
    gradients are deterministic on the backend.

    ``weight``, ``bias`` and ``residual`` must have ``x``'s dtype. Inside an
    autocast region they are converted to it, as torch's own norms accept
    mixed dtypes there.
    """
    return _norm(x, weight, bias, residual, eps, False, return_residual)


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    *,
    eps: float = 1e-5,
    residual: torch.Tensor | None = None,
    return_residual: bool = False,
):
    """
    RMS norm over the last axis, with an optional residual add.

    ``h = x + residual``; ``out = h / sqrt(mean(h^2) + eps) * weight``.

    Parameters
    ----------
    x : torch.Tensor
        ``[..., C]`` input.
    weight : torch.Tensor or None, optional
        ``[C]`` scale, x's dtype.
    eps : float, optional
        Epsilon added to the mean square.
    residual : torch.Tensor or None, optional
        Same shape and dtype as x; added to x before normalizing.
    return_residual : bool, optional
        Also return ``h = x + residual``.

    Returns
    -------
    torch.Tensor or tuple
        ``out``, or ``(out, h)`` when ``return_residual``.
    """
    return _norm(x, weight, None, residual, eps, True, return_residual)


def _norm(x, weight, bias, residual, eps, rms, return_residual):
    """
    Shared body of :func:`layer_norm` and :func:`rms_norm`.

    Parameters
    ----------
    x : torch.Tensor
        ``[..., C]`` input.
    weight, bias, residual : torch.Tensor or None
        Optional terms.
    eps : float
        Variance epsilon.
    rms : bool
        RMS norm.
    return_residual : bool
        Also return ``h = x + residual``.

    Returns
    -------
    torch.Tensor or tuple
        ``out``, or ``(out, h)``.
    """
    if torch.is_autocast_enabled(x.device.type):
        # As torch's own norms under autocast: terms in another float dtype
        # are converted (here to x's dtype, which the op computes in).
        weight, bias, residual = (
            t if t is None or t.dtype == x.dtype or not t.is_floating_point() else t.to(x.dtype)
            for t in (weight, bias, residual)
        )
    _validate(x, weight, bias, residual, rms)
    c = x.shape[-1]
    args = (
        x.reshape(-1, c),
        weight,
        bias,
        residual.reshape(-1, c) if residual is not None else None,
        float(eps),
        bool(rms),
    )
    out, h, _, _ = call_op(layer_norm_impls, _layer_norm_op, lambda *a: a, *args)
    out = out.view(x.shape)
    if not return_residual:
        return out
    return out, (h.view(x.shape) if residual is not None else x)


def _validate(x, weight, bias, residual, rms) -> None:
    """
    Validate one call through its op definition, then check device placement.

    Parameters
    ----------
    x : torch.Tensor
        Input.
    weight, bias, residual : torch.Tensor or None
        Optional terms.
    rms : bool
        RMS norm (takes no bias).

    Raises
    ------
    TypeError
        On a non-floating x or mismatched dtypes.
    ValueError
        On shape or device mismatches.
    """
    op = RMS_NORM if rms else LAYER_NORM
    terms = (("weight", weight), ("bias", bias), ("residual", residual))
    op.validate(spec(x), *(spec(t) if t is not None else None for _, t in terms))
    for name, t in terms:
        if t is not None and t.device != x.device:
            raise ValueError(f"{op.name}: {name} must be on x's device")


_CPU_DTYPES = (torch.float32, torch.float64)


# Forward: (x, weight, bias, residual, eps, rms) -> (out, h, mean, rstd), x and
# residual [N, C]; h is empty without a residual (the backward uses x).
layer_norm_impls = Dispatch("layer_norm")


# Backward: (grad_out, h, mean, rstd, weight, rms, need_weight, need_bias) ->
# (dh, dweight, dbias), the parameter gradients empty when not needed.
layer_norm_backward_impls = Dispatch("layer_norm_backward")


def _stat_dtype(dtype: torch.dtype) -> torch.dtype:
    """
    Return the statistics dtype for a data dtype.

    Parameters
    ----------
    dtype : torch.dtype
        Data dtype.

    Returns
    -------
    torch.dtype
        Float64 for float64 data, else float32.
    """
    return torch_dtype(stat_dtype(dtype_code(dtype)))


def _backend_supports(x, *_args) -> bool:
    """
    Report whether the compiled backend serves a call.

    Parameters
    ----------
    x : torch.Tensor
        The data (``x`` or ``grad_out``).
    *_args : Any
        The other arguments (unused).

    Returns
    -------
    bool
        The backend is in use, provides the layer-norm op, and supports the
        dtype on x's device.
    """
    if not (_backend.enabled() and hasattr(_backend.module(), "layer_norm_fwd_cpu")):
        return False
    if x.is_cuda:
        return dtype_code(x.dtype) in LAYER_NORM.data_dtypes
    return x.dtype in _CPU_DTYPES


def _ptr(t: torch.Tensor | None) -> int:
    """
    Return the data pointer of an optional tensor (0 for None).

    Parameters
    ----------
    t : torch.Tensor or None
        Tensor.

    Returns
    -------
    int
        Its data pointer, or 0.
    """
    return t.data_ptr() if t is not None else 0


@layer_norm_impls.register("backend", priority=30, supports=_backend_supports)
def _backend_forward(x, weight, bias, residual, eps, rms):
    """
    Run the forward on the backend.

    Parameters
    ----------
    x : torch.Tensor
        ``[N, C]`` input.
    weight, bias : torch.Tensor or None
        ``[C]`` affine parameters.
    residual : torch.Tensor or None
        ``[N, C]`` added to x first.
    eps : float
        Variance epsilon.
    rms : bool
        RMS norm instead of layer norm.

    Returns
    -------
    tuple of torch.Tensor
        ``(out, h, mean, rstd)``.
    """
    from physicsnemo_ops import _C

    n, c = x.shape
    x = x.contiguous()
    residual = residual.contiguous() if residual is not None else None
    weight = weight.contiguous() if weight is not None else None
    bias = bias.contiguous() if bias is not None else None
    out = torch.empty_like(x)
    h = torch.empty_like(x) if residual is not None else x.new_empty(0)
    mean = torch.empty(n, dtype=_stat_dtype(x.dtype), device=x.device)
    rstd = torch.empty_like(mean)
    args = (
        out.data_ptr(),
        mean.data_ptr(),
        rstd.data_ptr(),
        x.data_ptr(),
        n,
        c,
        int(dtype_code(x.dtype)),
        _ptr(weight),
        _ptr(bias),
        _ptr(residual),
        _ptr(h) if residual is not None else 0,
        float(eps),
        bool(rms),
    )
    if x.is_cuda:
        _C.layer_norm_fwd(*args, torch.cuda.current_stream(x.device).cuda_stream, x.device.index)
    else:
        _C.layer_norm_fwd_cpu(*args)
    return out, h, mean, rstd


@layer_norm_impls.register("native", priority=10, inline=True)
def _native_forward(x, weight, bias, residual, eps, rms):
    """
    Compute the forward with torch math.

    Parameters
    ----------
    x : torch.Tensor
        ``[N, C]`` input.
    weight, bias : torch.Tensor or None
        ``[C]`` affine parameters.
    residual : torch.Tensor or None
        ``[N, C]`` added to x first.
    eps : float
        Variance epsilon.
    rms : bool
        RMS norm instead of layer norm.

    Returns
    -------
    tuple of torch.Tensor
        ``(out, h, mean, rstd)``.
    """
    h = x + residual if residual is not None else x
    h_out = h if residual is not None else x.new_empty(0)
    acc = _stat_dtype(x.dtype)
    n, c = h.shape
    # aten's fused kernels, where their statistics come out in our dtype.
    if x.is_cuda or x.dtype in _CPU_DTYPES:
        if rms:
            out, rstd = torch.ops.aten._fused_rms_norm(h, [c], weight, eps)
            return out, h_out, torch.zeros(n, dtype=acc, device=x.device), rstd.view(n)
        out, mean, rstd = torch.ops.aten.native_layer_norm(h, [c], weight, bias, eps)
        return out, h_out, mean.view(n), rstd.view(n)
    hf = h.to(acc)
    if rms:
        mean = torch.zeros(hf.shape[:-1], dtype=acc, device=x.device)
        centered = hf
    else:
        mean = hf.mean(-1)
        centered = hf - mean[..., None]
    rstd = torch.rsqrt((centered * centered).mean(-1) + eps)
    y = centered * rstd[..., None]
    if weight is not None:
        y = y * weight.to(acc)
    if bias is not None:
        y = y + bias.to(acc)
    return y.to(x.dtype), h_out, mean, rstd


@layer_norm_backward_impls.register("backend", priority=30, supports=_backend_supports)
def _backend_backward(grad_out, h, mean, rstd, weight, rms, need_weight, need_bias):
    """
    Run the backward on the backend.

    Parameters
    ----------
    grad_out : torch.Tensor
        ``[N, C]`` cotangent of out.
    h : torch.Tensor
        ``[N, C]`` normalized input.
    mean, rstd : torch.Tensor
        ``[N]`` saved statistics.
    weight : torch.Tensor or None
        ``[C]`` weight.
    rms : bool
        RMS norm.
    need_weight, need_bias : bool
        Which parameter gradients to compute.

    Returns
    -------
    tuple of torch.Tensor
        ``(dh, dweight, dbias)`` (empty when not needed).
    """
    from physicsnemo_ops import _C

    n, c = h.shape
    grad_out, h = grad_out.contiguous(), h.contiguous()
    weight = weight.contiguous() if weight is not None else None
    dh = torch.empty_like(h)
    dw = h.new_empty(c) if need_weight else h.new_empty(0)
    db = h.new_empty(c) if need_bias else h.new_empty(0)
    args = (
        dh.data_ptr(),
        dw.data_ptr() if need_weight else 0,
        db.data_ptr() if need_bias else 0,
        grad_out.data_ptr(),
        h.data_ptr(),
        mean.data_ptr(),
        rstd.data_ptr(),
        _ptr(weight),
        n,
        c,
        int(dtype_code(h.dtype)),
        bool(rms),
    )
    if h.is_cuda:
        ws_bytes = int(_C.layer_norm_bwd_workspace_size(n, c))
        ws = torch.empty(max(ws_bytes, 1), dtype=torch.uint8, device=h.device)
        stream = torch.cuda.current_stream(h.device).cuda_stream
        _C.layer_norm_bwd(*args, ws.data_ptr(), ws_bytes, stream, h.device.index)
    else:
        _C.layer_norm_bwd_cpu(*args)
    return dh, dw, db


@layer_norm_backward_impls.register("native", priority=10, inline=True)
def _native_backward(grad_out, h, mean, rstd, weight, rms, need_weight, need_bias):
    """
    Compute the backward with torch math.

    Parameters
    ----------
    grad_out : torch.Tensor
        ``[N, C]`` cotangent of out.
    h : torch.Tensor
        ``[N, C]`` normalized input.
    mean, rstd : torch.Tensor
        ``[N]`` saved statistics.
    weight : torch.Tensor or None
        ``[C]`` weight.
    rms : bool
        RMS norm.
    need_weight, need_bias : bool
        Which parameter gradients to compute.

    Returns
    -------
    tuple of torch.Tensor
        ``(dh, dweight, dbias)`` (empty when not needed).
    """
    c = h.shape[1]
    # aten's fused backward, where it exists for these statistics.
    if not rms and (h.is_cuda or h.dtype in _CPU_DTYPES):
        dummy_bias = h.new_empty(c) if need_bias else None  # only its presence matters
        dh, dw, db = torch.ops.aten.native_layer_norm_backward(
            grad_out,
            h,
            [c],
            mean[:, None],
            rstd[:, None],
            weight,
            dummy_bias,
            [True, need_weight and weight is not None, need_bias],
        )
        return (
            dh,
            (dw if dw is not None else h.new_empty(0)),
            (db if db is not None else h.new_empty(0)),
        )
    if rms and h.is_cuda:
        dh, dw = torch.ops.aten._fused_rms_norm_backward(
            grad_out, h, [c], rstd[:, None], weight, [True, need_weight and weight is not None]
        )
        return dh, (dw if dw is not None else h.new_empty(0)), h.new_empty(0)
    acc = rstd.dtype
    g = grad_out.to(acc)
    xhat = (h.to(acc) - mean[:, None]) * rstd[:, None]
    gw = g * weight.to(acc) if weight is not None else g
    m_gwx = (gw * xhat).mean(-1, keepdim=True)
    m_gw = 0 if rms else gw.mean(-1, keepdim=True)
    dh = (rstd[:, None] * (gw - m_gw - xhat * m_gwx)).to(h.dtype)
    dw = (g * xhat).sum(0).to(h.dtype) if need_weight else h.new_empty(0)
    db = g.sum(0).to(h.dtype) if need_bias else h.new_empty(0)
    return dh, dw, db


@torch.library.custom_op("physicsnemo_ops::layer_norm", mutates_args=())
def _layer_norm_op(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    residual: torch.Tensor | None,
    eps: float,
    rms: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Normalize rows (custom-op entry point, any device).

    Parameters
    ----------
    x : torch.Tensor
        ``[N, C]`` input.
    weight, bias : torch.Tensor or None
        ``[C]`` affine parameters.
    residual : torch.Tensor or None
        ``[N, C]`` added to x first.
    eps : float
        Variance epsilon.
    rms : bool
        RMS norm instead of layer norm.

    Returns
    -------
    tuple of torch.Tensor
        ``(out, h, mean, rstd)``; ``h`` is empty without a residual.
    """
    out, h, mean, rstd = layer_norm_impls(x, weight, bias, residual, eps, rms)
    if residual is not None and h.data_ptr() == residual.data_ptr():  # pragma: no cover
        h = h.clone()
    return out.contiguous(), h.contiguous(), mean, rstd


@_layer_norm_op.register_fake
def _(x, weight, bias, residual, eps, rms):
    """Fake-tensor shape inference rule for torch.compile."""
    (out, _), (h, _), (rows, stat), _ = LAYER_NORM.abstract_eval(
        tuple(x.shape), dtype_code(x.dtype), residual is not None
    )
    stat = torch_dtype(stat)
    return (
        x.new_empty(out),
        x.new_empty(h),
        x.new_empty(rows, dtype=stat),
        x.new_empty(rows, dtype=stat),
    )


@torch.library.custom_op("physicsnemo_ops::layer_norm_backward", mutates_args=())
def _layer_norm_backward_op(
    grad_out: torch.Tensor,
    h: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor | None,
    rms: bool,
    need_weight: bool,
    need_bias: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Layer-norm backward (custom-op entry point, any device).

    Parameters
    ----------
    grad_out : torch.Tensor
        ``[N, C]`` cotangent of out.
    h : torch.Tensor
        ``[N, C]`` normalized input.
    mean, rstd : torch.Tensor
        ``[N]`` saved statistics.
    weight : torch.Tensor or None
        ``[C]`` weight.
    rms : bool
        RMS norm.
    need_weight, need_bias : bool
        Which parameter gradients to compute.

    Returns
    -------
    tuple of torch.Tensor
        ``(dh, dweight, dbias)`` (empty when not needed).
    """
    dh, dw, db = layer_norm_backward_impls(
        grad_out, h, mean, rstd, weight, rms, need_weight, need_bias
    )
    return dh.contiguous(), dw, db


@_layer_norm_backward_op.register_fake
def _(grad_out, h, mean, rstd, weight, rms, need_weight, need_bias):
    """Fake-tensor shape inference rule for torch.compile."""
    c = h.shape[1]
    return (
        h.new_empty(h.shape),
        h.new_empty(c if need_weight else 0),
        h.new_empty(c if need_bias else 0),
    )


def _setup(ctx, inputs, output) -> None:
    """
    Save the normalized input, the statistics and the parameters.

    Parameters
    ----------
    ctx : torch.autograd.function.FunctionCtx
        Autograd context.
    inputs : tuple
        Forward inputs ``(x, weight, bias, residual, eps, rms)``.
    output : tuple
        Forward outputs ``(out, h, mean, rstd)``.
    """
    x, weight, bias, residual, eps, rms = inputs
    _, h, mean, rstd = output
    has_residual = residual is not None
    ctx.save_for_backward(h if has_residual else x, mean, rstd, weight, bias, residual, x)
    ctx.meta = (eps, rms, has_residual)
    ctx.mark_non_differentiable(mean, rstd)
    ctx.set_materialize_grads(False)


def _backward(ctx, g_out, g_h, _g_mean, _g_rstd):
    """
    Input, residual and parameter gradients.

    Parameters
    ----------
    ctx : torch.autograd.function.FunctionCtx
        Context populated by ``_setup``.
    g_out : torch.Tensor or None
        Cotangent of out.
    g_h : torch.Tensor or None
        Cotangent of h (the residual stream, when returned).
    _g_mean, _g_rstd : None
        The statistics are non-differentiable.

    Returns
    -------
    tuple
        Gradients for ``(x, weight, bias, residual, eps, rms)``.
    """
    h, mean, rstd, weight, bias, residual, x = ctx.saved_tensors
    eps, rms, _ = ctx.meta
    need_x, need_w, need_b, need_r = ctx.needs_input_grad[:4]
    if torch.is_grad_enabled() and g_out is not None:  # double backward: recompute
        with torch.enable_grad():
            out = _native_forward(x, weight, bias, residual, eps, rms)[0]
            inputs = [
                (t, need)
                for t, need in ((x, need_x), (weight, need_w), (bias, need_b), (residual, need_r))
            ]
            wrt = [t for t, need in inputs if need]
            grads = iter(torch.autograd.grad(out, wrt, g_out, create_graph=True))
        dx, dw, db, dr = (next(grads) if need else None for _, need in inputs)
        if g_h is not None:
            dx = dx + g_h if dx is not None else None
            dr = dr + g_h if dr is not None else None
        return dx, dw, db, dr, None, None
    dh = dw = db = None
    if g_out is not None:
        dh, dw, db = _layer_norm_backward_op(
            g_out.contiguous(), h, mean, rstd, weight, rms, bool(need_w), bool(need_b)
        )
        dw = dw if need_w else None
        db = db if need_b else None
    if g_h is not None:
        dh = g_h if dh is None else dh + g_h
    return (dh if need_x else None), dw, db, (dh if need_r else None), None, None


_layer_norm_op.register_autograd(_backward, setup_context=_setup)
