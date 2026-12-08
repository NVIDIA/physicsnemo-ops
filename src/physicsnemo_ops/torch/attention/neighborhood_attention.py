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
2D neighborhood attention (torch frontend).

``attn_na2d`` computes NATTEN's ``na2d`` (odd window, dilation 1, not causal;
windows shift inside the grid at the borders so every query sees exactly
``kernel_h * kernel_w`` keys) on ``(B, H, W, heads, D)`` tensors.

Implementations (``PNO_IMPL=attn_na2d=<name>``):

* ``backend`` -- the compiled backend, forward and backward, for the calls
  it reports it serves (by dtype, head dim and precision); bitwise
  deterministic.
* ``native`` -- torch math, chunked over query rows: every query row's
  logits against its window rows, masked to its window columns. Serves every
  call (any dtype, device and precision, including fp32 ``"ieee"``) and is
  traced through under ``torch.compile``.

The backward runs on the backend when it serves the call, else
differentiates the native forward; a backward that is itself differentiated
(``create_graph=True``) always differentiates the native forward, so
higher-order gradients are exact.
"""

from __future__ import annotations

from jaxtyping import Float

import torch
from physicsnemo_ops import _C, _backend
from physicsnemo_ops._core.dispatch import Dispatch
from physicsnemo_ops._core.precision import PRECISION_CODE, PrecisionName, _explicit_precision
from physicsnemo_ops.ops.neighborhood_attention import ATTN_NA2D

from .._dispatch import deterministic, traced_call
from .._spec import dtype_code, spec, torch_dtype
from . import _CHUNK_ELEMS, _composite_vjp, _einsum, _use_dispatcher


def _strides(t: torch.Tensor) -> tuple[int, int, int, int]:
    """
    Return the (batch, row, column, head) element strides of a 5-D operand.

    Parameters
    ----------
    t : torch.Tensor
        ``(B, H, W, heads, D)`` tensor with a contiguous head dim.

    Returns
    -------
    tuple of int
        ``(stride(0), stride(1), stride(2), stride(3))``.
    """
    return t.stride(0), t.stride(1), t.stride(2), t.stride(3)


def _prep(t: torch.Tensor) -> torch.Tensor:
    """
    Make an operand acceptable to the backend without copying when possible.

    Parameters
    ----------
    t : torch.Tensor
        ``(B, H, W, heads, D)`` tensor.

    Returns
    -------
    torch.Tensor
        ``t`` itself when its head dim is contiguous and (CUDA) its address
        and other strides meet the backend's alignment; else a contiguous
        copy.
    """
    if t.stride(4) != 1:
        return t.contiguous()
    if not t.is_cuda:
        return t
    align = int(_C.attn_na2d_alignment)
    size = t.element_size()
    ok = all(s * size % align == 0 for s in _strides(t)) and t.data_ptr() % align == 0
    return t if ok else t.contiguous()


def _windows(n: int, k: int, device: torch.device) -> torch.Tensor:
    """
    Return the first key index of every query's window along one axis.

    Parameters
    ----------
    n : int
        Axis length.
    k : int
        Odd window size, ``<= n``.
    device : torch.device
        Where to build the index.

    Returns
    -------
    torch.Tensor
        ``(n,)`` int64 ``clamp(i - k // 2, 0, n - k)``.
    """
    return (torch.arange(n, device=device) - k // 2).clamp(0, n - k)


def _native_forward(q, k, v, kernel_h, kernel_w, scale, precision):
    """
    Compute attn_na2d as torch math, chunked over query rows.

    Each query row attends to the ``kernel_h`` key rows of its window over
    the full width, with the logits outside its window columns masked to
    -inf. GEMMs and the softmax run in ``promote(dtype, float32)`` at the
    resolved precision.

    Parameters
    ----------
    q, k, v : torch.Tensor
        ``(B, H, W, heads, D)``.
    kernel_h, kernel_w : int
        Odd window sizes.
    scale : float
        Attention scale.
    precision : str
        Resolved fp32 GEMM precision (see ``attention._einsum``).

    Returns
    -------
    tuple of torch.Tensor
        ``out`` ``(B, H, W, heads, D)`` in the input dtype, contiguous, and
        the natural-log float32 ``lse`` ``(B, heads, H, W)``.
    """
    batch, height, width, heads, _ = q.shape
    acc = torch.promote_types(q.dtype, torch.float32)  # f64 stays f64
    rows = _windows(height, kernel_h, q.device)
    cols = _windows(width, kernel_w, q.device)
    key_cols = torch.arange(width, device=q.device)
    # (W_q, 1, W_k): broadcast over the window rows of the logits.
    outside = ((key_cols < cols[:, None]) | (key_cols >= cols[:, None] + kernel_w))[:, None, :]
    step = max(1, _CHUNK_ELEMS // max(batch * heads * width * kernel_h * width, 1))
    outs, lses = [], []
    for y0 in range(0, height, step):
        y1 = min(height, y0 + step)
        idx = rows[y0:y1, None] + torch.arange(kernel_h, device=q.device)  # (n, kh)
        k_rows = k[:, idx].to(acc)  # (B, n, kh, W, heads, D)
        v_rows = v[:, idx].to(acc)
        logits = _einsum("bnxhd,bnizhd->bnhxiz", q[:, y0:y1].to(acc), k_rows, precision) * scale
        logits = logits.masked_fill(outside, float("-inf")).flatten(-2)
        lse = torch.logsumexp(logits, dim=-1)  # (B, n, heads, W)
        p = torch.exp(logits - lse[..., None]).unflatten(-1, (kernel_h, width))
        outs.append(_einsum("bnhxiz,bnizhd->bnxhd", p, v_rows, precision).to(q.dtype))
        lses.append(lse)
    out = torch.cat(outs, dim=1)
    lse = torch.cat(lses, dim=1).permute(0, 2, 1, 3).float().contiguous()
    return out, lse


@torch.compiler.assume_constant_result
def _backend_serves(dtype: int, dim_head: int, precision: int, cuda: bool) -> bool:
    """
    Ask the backend whether it serves attn_na2d operands.

    A constant while torch.compile traces (the ``supports`` check runs at
    trace time and cannot call into the extension).

    Parameters
    ----------
    dtype : int
        Operand dtype code.
    dim_head : int
        Head dim (0: whether some head dim is served).
    precision : int
        Precision code.
    cuda : bool
        CUDA (else CPU) operands.

    Returns
    -------
    bool
        Whether the installed backend serves them.
    """
    serves = getattr(_backend.module(), "attn_na2d_serves", None)
    return serves is not None and bool(serves(dtype, dim_head, precision, cuda))


def _backend_supports(q, k, v, kernel_h, kernel_w, scale, precision) -> bool:
    """
    Ask the backend whether it serves an attn_na2d call.

    Parameters
    ----------
    q, k, v : torch.Tensor
        Validated operands (dtype, device and head dim decide).
    kernel_h, kernel_w : int
        Window sizes (validated).
    scale : float
        Attention scale.
    precision : str
        Resolved precision name.

    Returns
    -------
    bool
        The backend is in use and serves the call.
    """
    if not _backend.enabled():
        return False
    # While torch.compile traces, the head dim may be symbolic: ask whether
    # some head dim is served (0); the custom op asks again with the real
    # one when it runs.
    dim_head = 0 if torch.compiler.is_compiling() else int(q.shape[-1])
    code = int(dtype_code(q.dtype))
    return bool(_backend_serves(code, dim_head, PRECISION_CODE[precision], q.is_cuda))


attn_na2d_impls = Dispatch("attn_na2d")


@attn_na2d_impls.register("backend", priority=30, supports=_backend_supports)
def _na2d_backend(q, k, v, kernel_h, kernel_w, scale, precision):
    """
    Run attn_na2d on the compiled backend (CUDA or CPU).

    Parameters
    ----------
    q, k, v : torch.Tensor
        ``(B, H, W, heads, D)``; strided views with a contiguous head dim are
        used in place.
    kernel_h, kernel_w : int
        Odd window sizes.
    scale : float
        Attention scale.
    precision : str
        Resolved precision name (CUDA only).

    Returns
    -------
    tuple of torch.Tensor
        ``(out, lse)`` as in :func:`_native_forward`.
    """
    q, k, v = _prep(q), _prep(k), _prep(v)
    batch, height, width, heads, dim = q.shape
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    lse = torch.empty((batch, heads, height, width), dtype=torch.float32, device=q.device)
    args = (
        out.data_ptr(),
        lse.data_ptr(),
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        batch,
        height,
        width,
        heads,
        dim,
        kernel_h,
        kernel_w,
        float(scale),
        int(dtype_code(q.dtype)),
    )
    strides = (*_strides(q), *_strides(k), *_strides(v))
    if not q.is_cuda:
        _C.attn_na2d_fwd_cpu(*args, *strides)
        return out, lse
    _C.attn_na2d_fwd(
        *args,
        torch.cuda.current_stream(q.device).cuda_stream,
        *strides,
        q.device.index,
        PRECISION_CODE[precision],
    )
    return out, lse


@attn_na2d_impls.register("native", priority=10, inline=True)
def _na2d_native(q, k, v, kernel_h, kernel_w, scale, precision):
    """
    Run attn_na2d as torch math (see :func:`_native_forward`).

    Parameters
    ----------
    q, k, v : torch.Tensor
        ``(B, H, W, heads, D)``.
    kernel_h, kernel_w : int
        Odd window sizes.
    scale : float
        Attention scale.
    precision : str
        Resolved fp32 GEMM precision.

    Returns
    -------
    tuple of torch.Tensor
        ``(out, lse)``.
    """
    return _native_forward(q, k, v, kernel_h, kernel_w, scale, precision)


@torch.library.custom_op("physicsnemo_ops::attn_na2d", mutates_args=())
def _attn_na2d_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kernel_h: int,
    kernel_w: int,
    scale: float,
    precision: str = "tf32",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run the selected implementation (custom-op entry point).

    Parameters
    ----------
    q, k, v : torch.Tensor
        ``(B, H, W, heads, D)``.
    kernel_h, kernel_w : int
        Odd window sizes.
    scale : float
        Attention scale.
    precision : str, optional
        Resolved precision name (a trace-time constant).

    Returns
    -------
    tuple of torch.Tensor
        ``out`` ``(B, H, W, heads, D)`` in the input dtype and the
        natural-log float32 ``lse`` ``(B, heads, H, W)``.
    """
    out, lse = attn_na2d_impls(q, k, v, kernel_h, kernel_w, scale, precision)
    return out, lse


@_attn_na2d_op.register_fake
def _(q, k, v, kernel_h, kernel_w, scale, precision="tf32"):
    """
    Shape rule of the forward.

    Parameters
    ----------
    q, k, v : torch.Tensor
        ``(B, H, W, heads, D)`` operands (only ``q``'s shape is read).
    kernel_h, kernel_w : int
        Window sizes.
    scale : float
        Attention scale.
    precision : str, optional
        Precision name.

    Returns
    -------
    tuple of torch.Tensor
        Empty ``out`` and ``lse`` of the forward's shapes.
    """
    (out_shape, out_dtype), (lse_shape, lse_dtype) = ATTN_NA2D.abstract_eval(
        tuple(q.shape), dtype_code(q.dtype)
    )
    return (
        torch.empty(out_shape, dtype=torch_dtype(out_dtype), device=q.device),
        q.new_empty(lse_shape, dtype=torch_dtype(lse_dtype)),
    )


def _native_backward(q, k, v, out, lse, grad_out, kernel_h, kernel_w, scale, precision):
    """
    First-order backward as torch math, chunked over query rows.

    Rebuilds each chunk's probabilities from its recomputed logits, so no
    attention matrix outlives its chunk; the row LSE is recomputed in the
    accumulation dtype too (the saved one is float32, too coarse for float64
    gradients). Key-row gradients of overlapping windows are summed with
    ``index_add_``, or in a fixed order (``scatter``) in deterministic mode.

    Parameters
    ----------
    q, k, v : torch.Tensor
        Forward inputs ``(B, H, W, heads, D)``.
    out : torch.Tensor
        Forward output.
    lse : torch.Tensor
        Forward LSE ``(B, heads, H, W)`` (unused: recomputed).
    grad_out : torch.Tensor
        Cotangent of ``out``.
    kernel_h, kernel_w : int
        Odd window sizes.
    scale : float
        Attention scale.
    precision : str
        Resolved fp32 GEMM precision.

    Returns
    -------
    tuple of torch.Tensor
        ``(dq, dk, dv)``, contiguous, in the input dtype.
    """
    del lse
    batch, height, width, heads, _ = q.shape
    acc = torch.promote_types(q.dtype, torch.float32)
    rows = _windows(height, kernel_h, q.device)
    cols = _windows(width, kernel_w, q.device)
    key_cols = torch.arange(width, device=q.device)
    outside = ((key_cols < cols[:, None]) | (key_cols >= cols[:, None] + kernel_w))[:, None, :]
    g = grad_out.to(acc)
    delta = (g * out.to(acc)).sum(-1).transpose(2, 3)  # (B, H, heads, W)
    dq = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    dk = torch.zeros(q.shape, dtype=acc, device=q.device)
    dv = torch.zeros(q.shape, dtype=acc, device=q.device)
    step = max(1, _CHUNK_ELEMS // max(batch * heads * width * kernel_h * width, 1))
    for y0 in range(0, height, step):
        y1 = min(height, y0 + step)
        idx = rows[y0:y1, None] + torch.arange(kernel_h, device=q.device)
        k_rows = k[:, idx].to(acc)
        v_rows = v[:, idx].to(acc)
        q_c = q[:, y0:y1].to(acc)
        g_c = g[:, y0:y1]
        logits = _einsum("bnxhd,bnizhd->bnhxiz", q_c, k_rows, precision) * scale
        logits = logits.masked_fill(outside, float("-inf"))
        lse_c = torch.logsumexp(logits.flatten(-2), dim=-1)  # (B, n, heads, W)
        p = torch.exp(logits - lse_c[..., None, None])
        dp = _einsum("bnxhd,bnizhd->bnhxiz", g_c, v_rows, precision)
        ds = p * (dp - delta[:, y0:y1, :, :, None, None]) * scale
        dq[:, y0:y1] = _einsum("bnhxiz,bnizhd->bnxhd", ds, k_rows, precision).to(q.dtype)
        flat = idx.flatten()
        _add_rows(dk, flat, _einsum("bnhxiz,bnxhd->bnizhd", ds, q_c, precision).flatten(1, 2))
        _add_rows(dv, flat, _einsum("bnhxiz,bnxhd->bnizhd", p, g_c, precision).flatten(1, 2))
    return dq, dk.to(q.dtype), dv.to(q.dtype)


def _add_rows(acc: torch.Tensor, rows: torch.Tensor, values: torch.Tensor) -> None:
    """
    ``acc[:, rows[i]] += values[:, i]``, summing repeated rows.

    Parameters
    ----------
    acc : torch.Tensor
        ``(B, H, ...)`` accumulator, updated in place.
    rows : torch.Tensor
        ``(n,)`` int64 row of ``acc`` each slice of ``values`` adds to.
    values : torch.Tensor
        ``(B, n, ...)`` slices to add.

    Notes
    -----
    ``index_add_`` by default; in deterministic mode the repeated rows are
    summed in a fixed order (``scatter`` with ``reduce="sum"``).
    """
    if not deterministic():
        acc.index_add_(1, rows, values)
        return
    from ..scatter import scatter

    acc += scatter(values.movedim(1, 0), rows, acc.shape[1]).movedim(0, 1)


@torch.library.custom_op("physicsnemo_ops::attn_na2d_bwd", mutates_args=())
def _attn_na2d_bwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    grad_out: torch.Tensor,
    kernel_h: int,
    kernel_w: int,
    scale: float,
    precision: str = "tf32",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    First-order backward (custom-op entry point).

    Follows the forward's implementation choice (``PNO_IMPL`` included):
    the backend, or the native chunked backward.

    Parameters
    ----------
    q, k, v : torch.Tensor
        Forward inputs.
    out, lse : torch.Tensor
        Forward outputs.
    grad_out : torch.Tensor
        Cotangent of ``out``.
    kernel_h, kernel_w : int
        Odd window sizes.
    scale : float
        Attention scale.
    precision : str, optional
        Resolved precision name.

    Returns
    -------
    tuple of torch.Tensor
        ``(dq, dk, dv)``, contiguous, in the input dtype.
    """
    impl = attn_na2d_impls.select(q, k, v, kernel_h, kernel_w, scale, precision)
    if impl.name != "backend":
        dq, dk, dv = _native_backward(
            q, k, v, out, lse, grad_out, kernel_h, kernel_w, scale, precision
        )
        return dq, dk, dv
    q, k, v, grad_out = _prep(q), _prep(k), _prep(v), _prep(grad_out)
    out, lse = out.contiguous(), lse.contiguous()
    batch, height, width, heads, dim = q.shape
    dq = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    dk = torch.empty_like(dq)
    dv = torch.empty_like(dq)
    delta = torch.empty_like(lse)
    args = (
        dq.data_ptr(),
        dk.data_ptr(),
        dv.data_ptr(),
        delta.data_ptr(),
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        out.data_ptr(),
        grad_out.data_ptr(),
        lse.data_ptr(),
        batch,
        height,
        width,
        heads,
        dim,
        kernel_h,
        kernel_w,
        float(scale),
        int(dtype_code(q.dtype)),
    )
    strides = (*_strides(q), *_strides(k), *_strides(v), *_strides(grad_out))
    if not q.is_cuda:
        _C.attn_na2d_bwd_cpu(*args, *strides)
        return dq, dk, dv
    _C.attn_na2d_bwd(
        *args,
        torch.cuda.current_stream(q.device).cuda_stream,
        *strides,
        q.device.index,
        PRECISION_CODE[precision],
    )
    return dq, dk, dv


@_attn_na2d_bwd_op.register_fake
def _(q, k, v, out, lse, grad_out, kernel_h, kernel_w, scale, precision="tf32"):
    """
    Shape rule of the backward.

    Parameters
    ----------
    q, k, v, out, lse, grad_out : torch.Tensor
        Backward inputs (only ``q``'s shape is read).
    kernel_h, kernel_w : int
        Window sizes.
    scale : float
        Attention scale.
    precision : str, optional
        Precision name.

    Returns
    -------
    tuple of torch.Tensor
        Empty ``(dq, dk, dv)`` shaped like ``q``, contiguous.
    """
    return tuple(torch.empty(q.shape, dtype=q.dtype, device=q.device) for _ in range(3))


def _setup(ctx, inputs, output) -> None:
    """
    Save residuals for the backward.

    Parameters
    ----------
    ctx : torch.autograd.function.FunctionCtx
        Autograd context.
    inputs : tuple
        Forward inputs ``(q, k, v, kernel_h, kernel_w, scale, precision)``.
    output : tuple
        Forward outputs ``(out, lse)``.
    """
    q, k, v, kernel_h, kernel_w, scale, precision = inputs
    out, lse = output
    ctx.save_for_backward(q, k, v, out, lse)
    ctx.window = (kernel_h, kernel_w)
    ctx.scale = scale
    ctx.precision = precision
    ctx.mark_non_differentiable(lse)
    ctx.set_materialize_grads(False)


def _backward(ctx, grad_out, grad_lse):
    """
    Backward of attn_na2d; the LSE output is non-differentiable.

    Parameters
    ----------
    ctx : torch.autograd.function.FunctionCtx
        Context populated by ``_setup``.
    grad_out : torch.Tensor or None
        Cotangent of ``out``.
    grad_lse : torch.Tensor or None
        Cotangent of ``lse`` (must be unused).

    Returns
    -------
    tuple
        Gradients for ``(q, k, v, kernel_h, kernel_w, scale, precision)``.

    Raises
    ------
    NotImplementedError
        If the LSE output received a gradient.
    """
    if grad_lse is not None:
        raise NotImplementedError("attn_na2d: the lse output is non-differentiable")
    if grad_out is None:
        return (None,) * 7
    q, k, v, out, lse = ctx.saved_tensors
    kh, kw = ctx.window
    if torch.is_grad_enabled():  # double backward
        dq, dk, dv = _composite_vjp(
            lambda q_, k_, v_: _native_forward(q_, k_, v_, kh, kw, ctx.scale, ctx.precision)[0],
            (q, k, v),
            grad_out,
        )
    else:
        dq, dk, dv = _attn_na2d_bwd_op(
            q, k, v, out, lse, grad_out, kh, kw, ctx.scale, ctx.precision
        )
    return dq, dk, dv, None, None, None, None


_attn_na2d_op.register_autograd(_backward, setup_context=_setup)


@_attn_na2d_op.register_vmap
def _(info, in_dims, q, k, v, kernel_h, kernel_w, scale, precision="tf32"):
    """
    Batch rule: fold the mapped axis into the batch dimension.

    Parameters
    ----------
    info : torch._library.custom_ops.VmapInfo
        Batch size information.
    in_dims : tuple
        Mapped axis of each argument (None for unmapped).
    q, k, v : torch.Tensor
        Operands with one extra mapped axis where ``in_dims`` says so.
    kernel_h, kernel_w : int
        Window sizes.
    scale : float
        Attention scale.
    precision : str, optional
        Precision name.

    Returns
    -------
    tuple
        ``((out, lse), (0, 0))`` with the mapped axis leading.
    """
    size = info.batch_size

    def lead(t, dim):
        """
        Fold the mapped axis of one operand into its batch dimension.

        Parameters
        ----------
        t : torch.Tensor
            Operand.
        dim : int or None
            Its mapped axis (None: broadcast over the batch).

        Returns
        -------
        torch.Tensor
            ``(size * B, H, W, heads, D)``.
        """
        t = t.unsqueeze(0).expand(size, *t.shape) if dim is None else t.movedim(dim, 0)
        return t.flatten(0, 1)

    q, k, v = (lead(t, d) for t, d in zip((q, k, v), in_dims[:3], strict=True))
    out, lse = _attn_na2d_op(q, k, v, kernel_h, kernel_w, scale, precision)
    return (out.unflatten(0, (size, -1)), lse.unflatten(0, (size, -1))), (0, 0)


def _prep_call(q, k, v, kernel_size, scale, precision):
    """
    Validate a public call and resolve its static arguments.

    Parameters
    ----------
    q, k, v : torch.Tensor
        ``(B, H, W, heads, D)`` operands.
    kernel_size : int or tuple of int
        Odd window size, or ``(kernel_h, kernel_w)``.
    scale : float or None
        Attention scale; defaults to ``D ** -0.5``.
    precision : str or None
        Requested fp32 precision; defaults to ``"tf32"``.

    Returns
    -------
    tuple
        ``(q, k, v, kernel_h, kernel_w, scale, precision)``, the
        implementations' arguments.
    """
    kh, kw = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
    kh, kw = int(kh), int(kw)
    if scale is None:
        scale = q.shape[-1] ** -0.5
    ATTN_NA2D.validate(spec(q), spec(k), spec(v), kh, kw, scale)
    prec: PrecisionName = _explicit_precision("attn_na2d", precision, None) or "tf32"
    return q, k, v, kh, kw, float(scale), prec


def attn_na2d(
    q: Float[torch.Tensor, "batch height width heads dim_head"],
    k: Float[torch.Tensor, "batch height width heads dim_head"],
    v: Float[torch.Tensor, "batch height width heads dim_head"],
    kernel_size: int | tuple[int, int],
    *,
    scale: float | None = None,
    precision: PrecisionName | None = None,
    return_lse: bool = False,
):
    """
    2D neighborhood attention with NATTEN's window semantics.

    ``out[b,y,x,h] = softmax_{(i,j) in N(y,x)}(q[b,y,x,h] . k[b,i,j,h] *
    scale) @ v[b,i,j,h]``, where ``N(y,x)`` is the ``kernel_h x kernel_w``
    window centred on ``(y, x)`` and shifted inside the grid at the borders
    (dilation 1, not causal), as NATTEN's ``na2d``.

    Parameters
    ----------
    q : Float[torch.Tensor, "batch height width heads dim_head"]
        Queries. Strided views with a contiguous head dim (e.g. slices of a
        fused qkv projection) are read in place where the backend can.
    k : Float[torch.Tensor, "batch height width heads dim_head"]
        Keys, same shape, dtype and device.
    v : Float[torch.Tensor, "batch height width heads dim_head"]
        Values, same shape, dtype and device.
    kernel_size : int or tuple of int
        Odd window size, or ``(kernel_h, kernel_w)``; at most ``(H, W)``.
    scale : float, optional
        Attention scale; defaults to ``dim_head ** -0.5``.
    precision : {"tf32", "tf32x3", "ieee"} or None, optional
        float32 GEMM class; defaults to ``"tf32"`` (torch's TF32 flags do
        not change it): ``"tf32"`` rounds GEMM operands to TF32 with fp32
        statistics, ``"tf32x3"`` is split-TF32 (fp32-class) and ``"ieee"``
        is full fp32. Other dtypes ignore it.
    return_lse : bool, optional
        Also return the natural-log float32 log-sum-exp
        ``(batch, heads, height, width)`` (non-differentiable).

    Returns
    -------
    torch.Tensor or tuple
        ``out`` ``(batch, height, width, heads, dim_head)`` in the input
        dtype, or ``(out, lse)`` when ``return_lse``.

    Raises
    ------
    TypeError
        For mixed or non-floating dtypes.
    ValueError
        For mismatched shapes or devices, an even window, a window larger
        than the grid, or a non-finite scale.

    Notes
    -----
    The backend serves the calls it reports it can (by dtype, head dim and
    precision); its forward and backward are bitwise deterministic. Other
    calls, and every call without the backend, run the native
    implementation, whose backward sums overlapping windows' key gradients
    in a fixed order in deterministic mode. ``PNO_ATTN_ROUTE`` does not
    apply.
    """
    args = _prep_call(q, k, v, kernel_size, scale, precision)
    if torch.compiler.is_compiling():
        out, lse = traced_call(attn_na2d_impls, _attn_na2d_op, *args)
    elif _use_dispatcher(q, k, v):
        out, lse = _attn_na2d_op(*args)
    else:
        out, lse = attn_na2d_impls(*args)
    return (out, lse) if return_lse else out
