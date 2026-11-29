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
Torch frontend for the ``epilogue`` op: the elementwise tail of a GEMM-like op.

``out = (act(y * scale + bias) + residual).to(out_dtype)``; every term is
optional.

Ops that dispatch to the backend are opaque to a compiler, which cannot fuse
their neighbouring elementwise work, so they take it as parameters instead.
This op is the common definition: the ``native`` implementation is torch math
(inlined, so ``torch.compile`` fuses it into the producer); the ``backend``
implementation dispatches to the compiled backend.
"""

from __future__ import annotations

from jaxtyping import Float

import torch
from physicsnemo_ops import _backend
from physicsnemo_ops._core.dispatch import Dispatch
from physicsnemo_ops.ops.epilogue import EPILOGUE, backend_serves
from physicsnemo_ops.ops.fused_mlp import Activation, resolve_activation

from ._dispatch import call_op
from ._spec import dtype_code, spec
from .fused_mlp import _act


def epilogue(
    y: Float[torch.Tensor, "... c"],
    *,
    bias: Float[torch.Tensor, " c"] | None = None,
    activation: str | int | Activation = "identity",
    residual: Float[torch.Tensor, "... c"] | None = None,
    scale: float | None = None,
    out_dtype: torch.dtype | None = None,
    negative_slope: float = 0.01,
) -> Float[torch.Tensor, "... c"]:
    """
    Apply ``(act(y * scale + bias) + residual).to(out_dtype)``.

    Parameters
    ----------
    y : Float[torch.Tensor, "... c"]
        Input; the last axis is the channel axis.
    bias : Float[torch.Tensor, " c"] or None, optional
        Per-channel bias, y's dtype.
    activation : str or int or Activation, optional
        As for ``fused_mlp`` (``"identity"`` by default).
    residual : Float[torch.Tensor, "... c"] or None, optional
        Added after the activation; y's shape, ``out_dtype``.
    scale : float or None, optional
        Multiplies y before the bias (default 1).
    out_dtype : torch.dtype or None, optional
        Output dtype (default: y's).
    negative_slope : float, optional
        Slope for ``leaky_relu``.

    Returns
    -------
    Float[torch.Tensor, "... c"]
        The result, y's shape, ``out_dtype``.

    Notes
    -----
    A 16-bit ``y`` with a 16-bit ``out_dtype`` is rounded once, at the end.
    Differentiable (any order) in ``y``, ``bias`` and ``residual``.
    """
    act = int(resolve_activation(activation, "epilogue"))
    out_dtype = y.dtype if out_dtype is None else out_dtype
    _validate(y, bias, residual, out_dtype, scale)
    args = (
        y,
        bias,
        residual,
        act,
        float(negative_slope),
        1.0 if scale is None else float(scale),
        out_dtype,
    )
    out: torch.Tensor = call_op(epilogue_impls, _epilogue_op, lambda *a: a, *args)
    return out


def _validate(y, bias, residual, out_dtype, scale=None) -> None:
    """
    Validate a call through the op definition.

    Parameters
    ----------
    y : torch.Tensor
        Input.
    bias, residual : torch.Tensor or None
        Optional terms.
    out_dtype : torch.dtype
        Output dtype.

    scale : float or None, optional
        The multiplier.

    Raises
    ------
    TypeError
        If the definition rejects a dtype.
    ValueError
        If the definition rejects a shape or device.
    """
    EPILOGUE.validate(
        spec(y),
        spec(bias) if bias is not None else None,
        spec(residual) if residual is not None else None,
        dtype_code(out_dtype),
        scale,
    )


epilogue_impls = Dispatch("epilogue")


def _backend_supports(y, bias, residual, act, slope, scale, out_dtype) -> bool:
    """
    Report whether the compiled backend serves a call.

    Parameters
    ----------
    y, bias, residual : torch.Tensor or None
        The op's tensors.
    act, slope, scale : int, float, float
        Activation code, leaky-ReLU slope, scale.
    out_dtype : torch.dtype
        Output dtype.

    Returns
    -------
    bool
        The backend is in use, provides the epilogue op, and supports the
        dtypes on y's device.
    """
    if not (_backend.enabled() and hasattr(_backend.module(), "epilogue_fwd_cpu")):
        return False
    return backend_serves(dtype_code(y.dtype), dtype_code(out_dtype), y.is_cuda)


@epilogue_impls.register("backend", priority=30, supports=_backend_supports)
def _backend_run(y, bias, residual, act, slope, scale, out_dtype):
    """
    Run the epilogue on the backend.

    Parameters
    ----------
    y : torch.Tensor
        ``[..., C]`` input.
    bias : torch.Tensor or None
        ``[C]``, y's dtype.
    residual : torch.Tensor or None
        Shape of y, dtype ``out_dtype``.
    act : int
        `Activation` code.
    slope : float
        Leaky-ReLU slope.
    scale : float
        Multiplies y before the bias.
    out_dtype : torch.dtype
        Output dtype.

    Returns
    -------
    torch.Tensor
        ``out``, y's shape.
    """
    from physicsnemo_ops import _C

    c = y.shape[-1]
    y2 = y.reshape(-1, c).contiguous()
    out = torch.empty(y2.shape, dtype=out_dtype, device=y.device)
    b = bias.contiguous() if bias is not None else None
    r = residual.reshape(-1, c).contiguous() if residual is not None else None
    args = (
        out.data_ptr(),
        y2.data_ptr(),
        y2.shape[0],
        c,
        int(dtype_code(y.dtype)),
        int(dtype_code(out_dtype)),
        b.data_ptr() if b is not None else 0,
        r.data_ptr() if r is not None else 0,
        act,
        slope,
        scale,
    )
    if y.is_cuda:
        _C.epilogue_fwd(*args, torch.cuda.current_stream(y.device).cuda_stream, y.device.index)
    else:
        _C.epilogue_fwd_cpu(*args)
    return out.view(y.shape)


@epilogue_impls.register("native", priority=10, inline=True)
def _native_run(y, bias, residual, act, slope, scale, out_dtype):
    """
    Compute the epilogue with torch math.

    Parameters
    ----------
    y : torch.Tensor
        ``[..., C]`` input.
    bias : torch.Tensor or None
        ``[C]`` (or broadcastable to y).
    residual : torch.Tensor or None
        Broadcastable to y.
    act : int
        `Activation` code.
    slope : float
        Leaky-ReLU slope.
    scale : float
        Multiplies y before the bias.
    out_dtype : torch.dtype
        Output dtype.

    Returns
    -------
    torch.Tensor
        ``out``.
    """
    acc = torch.promote_types(y.dtype, torch.float32)  # float64 stays float64
    z = y.to(acc)
    if scale != 1.0:
        z = z * scale
    if bias is not None:
        z = z + bias.to(acc)
    z = _act(z, act, slope)
    if residual is not None:
        z = z + residual.to(acc)
    return z.to(out_dtype)


@torch.library.custom_op("physicsnemo_ops::epilogue", mutates_args=())
def _epilogue_op(
    y: torch.Tensor,
    bias: torch.Tensor | None,
    residual: torch.Tensor | None,
    act: int,
    slope: float,
    scale: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """
    Apply the epilogue (custom-op entry point, any device).

    Parameters
    ----------
    y : torch.Tensor
        ``[..., C]`` input.
    bias : torch.Tensor or None
        ``[C]``, y's dtype.
    residual : torch.Tensor or None
        Shape of y, dtype ``out_dtype``.
    act : int
        `Activation` code.
    slope : float
        Leaky-ReLU slope.
    scale : float
        Multiplies y before the bias.
    out_dtype : torch.dtype
        Output dtype.

    Returns
    -------
    torch.Tensor
        ``out``, contiguous, y's shape.
    """
    out: torch.Tensor = epilogue_impls(y, bias, residual, act, slope, scale, out_dtype).contiguous()
    # A custom op must not return its input: the identity epilogue would.
    return out.clone() if out.data_ptr() == y.data_ptr() else out


@_epilogue_op.register_fake
def _(y, bias, residual, act, slope, scale, out_dtype):
    """Fake-tensor shape inference rule for torch.compile."""
    shape, _ = EPILOGUE.abstract_eval(tuple(y.shape), dtype_code(out_dtype))
    return y.new_empty(shape, dtype=out_dtype)


def _setup(ctx, inputs, output) -> None:
    """
    Save y and the bias (the backward recomputes the pre-activation).

    Parameters
    ----------
    ctx : torch.autograd.function.FunctionCtx
        Autograd context.
    inputs : tuple
        Forward inputs.
    output : torch.Tensor
        Forward output (unused).
    """
    y, bias, residual, act, slope, scale, out_dtype = inputs
    ctx.save_for_backward(y, bias)
    ctx.meta = (act, slope, scale, out_dtype, residual is not None)
    ctx.residual_dtype = residual.dtype if residual is not None else None


def _backward(ctx, g):
    """
    Differentiate the native recompute (exact at any order).

    Parameters
    ----------
    ctx : torch.autograd.function.FunctionCtx
        Context populated by ``_setup``.
    g : torch.Tensor
        Cotangent of ``out``.

    Returns
    -------
    tuple
        Gradients for ``(y, bias, residual, act, slope, scale, out_dtype)``.
    """
    y, bias = ctx.saved_tensors
    act, slope, scale, out_dtype, has_residual = ctx.meta
    need_y, need_b, need_r = ctx.needs_input_grad[:3]
    dy = db = None
    if need_y or need_b:
        create = torch.is_grad_enabled()  # double backward: keep the graph
        with torch.enable_grad():
            yy = y if create else y.detach().requires_grad_(need_y)
            bb = bias if (create or bias is None) else bias.detach().requires_grad_(need_b)
            out = _native_run(yy, bb, None, act, slope, scale, out_dtype)
            wrt = [t for t, need in ((yy, need_y), (bb, need_b)) if need]
            grads = iter(torch.autograd.grad(out, wrt, g, create_graph=create))
        dy = next(grads) if need_y else None
        db = next(grads) if need_b else None
    dr = g.to(ctx.residual_dtype) if (has_residual and need_r) else None
    return dy, db, dr, None, None, None, None


_epilogue_op.register_autograd(_backward, setup_context=_setup)


@_epilogue_op.register_vmap
def _(info, in_dims, y, bias, residual, act, slope, scale, out_dtype):
    """Vmap rule: the mapped axis becomes a leading axis of y."""
    y_dim, b_dim, r_dim = in_dims[:3]
    size = info.batch_size
    y = y.movedim(y_dim, 0) if y_dim is not None else y.expand(size, *y.shape)
    if residual is not None:
        residual = residual.movedim(r_dim, 0) if r_dim is not None else residual.expand(y.shape)
    if b_dim is not None:  # a per-sample bias: broadcast it in torch math
        b = bias.movedim(b_dim, 0).reshape(size, *([1] * (y.ndim - 2)), -1)
        return _native_run(y, b, residual, act, slope, scale, out_dtype), 0
    return _epilogue_op(y, bias, residual, act, slope, scale, out_dtype), 0
