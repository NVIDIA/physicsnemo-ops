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
Torch custom-op frontends for the attention family.

The ops, the same in every frontend:

``attn_sdpa(q, k, v)``
    Scaled dot-product attention: every query attends over every key.
``attn_lse_reduce(q, k, v)``
    The same math, for pooling many tokens into a few query rows.
``attn_apply(kq, keys, values, key_bias=None)``
    Every token attends over a small set of keys.
``slice_attn_softmax_reduce(logits, fx)``
    Slice encode from slice logits the model computed: the unnormalized
    per-slice sums of physics attention.
``slice_attn_flash_encode(x_mid, fx_mid, w_slice, bias, inv_tau)``
    Slice encode that computes the slice logits from the projection too.

Two reference compositions show how they combine:
``physics_attention.slice_attention`` (Transolver) and
``flare_attention.flare_attention`` (FLARE).

``attn_sdpa``, ``attn_lse_reduce`` and ``attn_apply`` are custom ops
(compile-safe via ``register_fake``) with vmap rules that fold the mapped
axis into the batch dimension, a dispatch fast path, and autograd. Each
runs on the backend when it serves the call and otherwise as composite
torch math.

Backward routing (``PNO_ATTN_BWD``): the default tries the backend's
backward when it serves the call, then aten's memory-efficient backward,
and finally the composite chunked backward. ``aten`` and
``composite`` select those routes directly; ``PNO_ATTN_ROUTE`` (``auto`` /
``exact`` / ``tensor``) overrides the backend route per op.
The composite is flash-style: probabilities are rebuilt per chunk, so no
attention matrix is materialized, and it is traceable and
double-differentiable. The backend backward is first-order only (a
double-backward request re-runs autograd through the composite).
The LSE outputs are non-differentiable.

fp32 precision: ``precision=`` (``"ieee"``, ``"tf32x3"``, ``"tf32"``;
``allow_tf32=`` is an alias) wins; otherwise the ``PNO_ATTN_ROUTE`` override,
otherwise ``"tf32"``. torch's TF32 flags do not change the default. The
composite backwards honor the resolved precision without touching torch's
process-global flags (see ``_gemm``).
"""

from __future__ import annotations

import functools
from collections.abc import Callable

from jaxtyping import Float

import torch
from physicsnemo_ops import _backend
from physicsnemo_ops._core.dispatch import Dispatch
from physicsnemo_ops._core.precision import (
    PRECISION_CODE,
    PrecisionName,
    attention_backward,
    attention_route,
    backward_policy,
    no_tensor_kernel,
    resolve_precision,
)
from physicsnemo_ops._core.registry import OpDef
from physicsnemo_ops.ops.attention import ATTN_APPLY, ATTN_LSE_REDUCE, ATTN_SDPA, backend_serves

from .._dispatch import (
    _dispatch_mode_depth,
    _functorch_active,
    _jit_is_tracing,
    fresh_outputs,
    traced_call,
)
from .._spec import dtype_code, spec, torch_dtype

# The definition of each (B, H, S|N, D) op, by backend entry point.
_BHND_DEFS = {"sdpa": ATTN_SDPA, "lse": ATTN_LSE_REDUCE}

# Elements per recompute buffer in the chunked backwards (~64 MB fp32).
_CHUNK_ELEMS = 1 << 24


@torch.compiler.assume_constant_result  # read at trace time, like the matmuls
def _torch_matmul_tf32() -> bool:
    """
    Whether torch's fp32 matmuls may currently round operands to TF32.

    Returns
    -------
    bool
        Reads ``torch.backends.cuda.matmul.fp32_precision`` (torch >= 2.9)
        or the legacy ``allow_tf32``. Only :func:`_gemm` uses it, to keep
        ``"ieee"`` composites fp32-class; it never picks the default.
    """
    matmul = torch.backends.cuda.matmul
    try:
        value = matmul.fp32_precision
    except AttributeError:
        return bool(matmul.allow_tf32)
    return bool(value == "tf32")


@torch.compiler.assume_constant_result
def _resolve(op: str, route_op: str, precision, allow_tf32) -> PrecisionName:
    """
    Resolve a call's fp32 precision (explicit > env override > ``"tf32"``).

    Under ``torch.compile`` this runs once at trace time and its result is
    baked into the graph.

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
    str
        The resolved precision name.
    """
    return resolve_precision(op, route_op, precision, allow_tf32)


def _tf32_head(t: torch.Tensor) -> torch.Tensor:
    """
    Truncate fp32 values to their TF32-representable head (10-bit mantissa).

    Parameters
    ----------
    t : torch.Tensor
        A float32 tensor.

    Returns
    -------
    torch.Tensor
        ``t`` with the low 13 mantissa bits cleared (detached).
    """
    return (t.detach().view(torch.int32) & -8192).view(torch.float32)


def _gemm(
    fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    a: torch.Tensor,
    b: torch.Tensor,
    precision: str,
) -> torch.Tensor:
    """
    Run a bilinear GEMM ``fn(a, b)`` at ``precision`` without global flags.

    fp32 ``"ieee"``/``"tf32x3"`` while torch's flag allows TF32 splits each
    operand into a TF32-exact head plus residual and sums three products
    (3xTF32, fp32-class) — cuBLAS may round operands to TF32 but the heads
    are exact and the dropped residual-residual term is ~2^-22 relative.
    ``"tf32"`` runs whatever torch's flag selects (strict when it is off).

    Parameters
    ----------
    fn : callable
        Bilinear map (``torch.matmul`` or an einsum).
    a : torch.Tensor
        First operand.
    b : torch.Tensor
        Second operand.
    precision : str
        Resolved precision name.

    Returns
    -------
    torch.Tensor
        ``fn(a, b)`` at the requested precision class.
    """
    if a.dtype is not torch.float32 or precision == "tf32" or not _torch_matmul_tf32():
        return fn(a, b)
    # Residuals are constants and heads carry the gradient, so first-order
    # derivatives of the sum are exact (a_hi + a_lo == a).
    a_lo = (a - _tf32_head(a)).detach()
    b_lo = (b - _tf32_head(b)).detach()
    a_hi = a - a_lo
    b_hi = b - b_lo
    return fn(a_hi, b_hi) + (fn(a_hi, b_lo) + fn(a_lo, b_hi))


def _einsum(eq: str, a: torch.Tensor, b: torch.Tensor, precision: str) -> torch.Tensor:
    """
    Two-operand einsum at ``precision`` (see :func:`_gemm`).

    Parameters
    ----------
    eq : str
        Einsum equation.
    a : torch.Tensor
        First operand.
    b : torch.Tensor
        Second operand.
    precision : str
        Resolved precision name.

    Returns
    -------
    torch.Tensor
        The contraction.
    """
    return _gemm(lambda x, y: torch.einsum(eq, x, y), a, b, precision)


def _use_dispatcher(*tensors: torch.Tensor | None) -> bool:
    """
    Report whether a call must route through the torch dispatcher.

    Parameters
    ----------
    *tensors : torch.Tensor or None
        The op's tensor operands.

    Returns
    -------
    bool
        True when compile, tracing, autograd, functorch transforms,
        dispatch modes, subclasses, or non-CUDA devices are in play.
    """
    if torch.compiler.is_compiling() or _jit_is_tracing():
        return True
    for t in tensors:
        if t is None:
            continue
        if type(t) is not torch.Tensor or not t.is_cuda or t.requires_grad:
            return True
    return (
        _functorch_active()
        or _dispatch_mode_depth() > 0
        or torch.overrides.has_torch_function(tuple(t for t in tensors if t is not None))
    )


def _new_outputs(
    opdef: OpDef, q: torch.Tensor, **kwargs: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Allocate the ``(out, lse)`` pair an op definition describes.

    Parameters
    ----------
    opdef : OpDef
        The op's definition.
    q : torch.Tensor
        Queries (shape, dtype and device decide; a fake tensor is fine).
    **kwargs : bool
        Extra ``abstract_eval`` arguments.

    Returns
    -------
    tuple of torch.Tensor
        Uninitialized, contiguous ``(out, lse)`` on the device of ``q``.
    """
    (out_shape, out_dtype), (lse_shape, lse_dtype) = opdef.abstract_eval(
        tuple(q.shape), dtype_code(q.dtype), **kwargs
    )
    return (
        q.new_empty(out_shape, dtype=torch_dtype(out_dtype)),
        q.new_empty(lse_shape, dtype=torch_dtype(lse_dtype)),
    )


def _require_backend_dtype(q: torch.Tensor) -> None:
    """
    Refuse to hand the backend a dtype it does not serve on ``q``'s device.

    The op itself accepts the dtype (the composite serves it); this only
    guards a direct call of a backend implementation.

    Parameters
    ----------
    q : torch.Tensor
        Queries (dtype and device decide).

    Raises
    ------
    TypeError
        If the backend does not serve the dtype there.
    """
    if not backend_serves(dtype_code(q.dtype), q.is_cuda):
        raise TypeError(f"attention: the backend does not serve {q.dtype} on {q.device.type}")


def _backend_route(
    route_op: str,
    dtype: torch.dtype,
    precision: str,
    dim_head: int,
    n_kv: int = 0,
    key_bias: bool = False,
    scale: float = 1.0,
) -> str:
    """
    Ask the backend how it serves a call.

    Parameters
    ----------
    route_op : str
        Route-table op (``lse_reduce``, ``apply``, ``lse_reduce_bwd``,
        ``apply_bwd``).
    dtype : torch.dtype
        Element type of the attention operands.
    precision : str
        Resolved fp32 precision name.
    dim_head : int
        Head dimension of the call.
    n_kv : int, optional
        Number of keys.
    key_bias : bool, optional
        Whether the call carries a key bias.
    scale : float, optional
        Attention scale (used with a key bias).

    Returns
    -------
    str
        ``"forced"`` (the backend route is pinned: errors propagate),
        ``"auto"`` (try the backend, fall back when it rejects the shape)
        or ``"off"``.
    """
    from physicsnemo_ops import _C

    if not _backend.enabled():
        return "off"
    return str(
        _C.attn_fused_route(
            route_op,
            int(dtype_code(dtype)),
            PRECISION_CODE[precision],
            int(dim_head),
            int(n_kv),
            bool(key_bias),
            float(scale),
        )
    )


def _bwd_served(q: torch.Tensor, n_kv: int) -> bool:
    """
    Ask the backend whether its backward serves these extents.

    Parameters
    ----------
    q : torch.Tensor
        Queries ``(B, H, Nq, D)`` (a view is fine).
    n_kv : int
        Number of keys.

    Returns
    -------
    bool
        False without the backend or when it declines.
    """
    from physicsnemo_ops import _C

    if not _backend.enabled() or not backend_serves(dtype_code(q.dtype), True):
        return False
    batch, heads, n_q, dim_head = q.shape
    return bool(
        _C.attn_sdpa_bwd_serves(
            batch, heads, n_q, n_kv, dim_head, int(dtype_code(q.dtype)), q.device.index
        )
    )


def _token_major(t: torch.Tensor) -> bool:
    """
    Whether ``t`` is the ``(B, H, N, D)`` view of a contiguous ``(B, N, H, D)`` tensor.

    Parameters
    ----------
    t : torch.Tensor
        A 4-D ``(B, H, N, D)`` operand.

    Returns
    -------
    bool
        True for the head-transposed view of token-major features (and not
        also contiguous, as with one head).
    """
    b, h, n, d = t.shape
    return (
        not t.is_contiguous()
        and t.stride(3) == 1
        and t.stride(1) == d
        and t.stride(2) == h * d
        and (b == 1 or t.stride(0) == n * h * d)
    )


def _empty_layout(ref: torch.Tensor, bnhd: bool) -> torch.Tensor:
    """
    Empty tensor of ``ref``'s shape, token-major (``_token_major``) or contiguous.

    Token-major operands get token-major gradients, so the gradient of the
    ``(B, N, H * D)`` features they view needs no strided copy.

    Parameters
    ----------
    ref : torch.Tensor
        A 4-D ``(B, H, N, D)`` operand.
    bnhd : bool
        Token-major (else contiguous).

    Returns
    -------
    torch.Tensor
        The uninitialized result.
    """
    if bnhd:
        b, h, n, d = ref.shape
        return ref.new_empty((b, n, h, d)).transpose(1, 2)
    return ref.new_empty(ref.shape)


def _to_layout(t: torch.Tensor, bnhd: bool) -> torch.Tensor:
    """
    ``t`` in the layout ``_empty_layout`` gives, copied only if it differs.

    Parameters
    ----------
    t : torch.Tensor
        A 4-D ``(B, H, N, D)`` tensor.
    bnhd : bool
        Token-major (else contiguous).

    Returns
    -------
    torch.Tensor
        ``t`` in that layout.
    """
    if bnhd:
        return t if _token_major(t) else t.transpose(1, 2).contiguous().transpose(1, 2)
    return t.contiguous()


def _prep4(t: torch.Tensor) -> torch.Tensor:
    """
    Make a 4-D operand's innermost dimension contiguous.

    Parameters
    ----------
    t : torch.Tensor
        Operand (already validated).

    Returns
    -------
    torch.Tensor
        ``t``, made innermost-contiguous if needed (other strides pass
        through).
    """
    return t if t.stride(-1) == 1 else t.contiguous()


def _bhnd_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    kind: str,
    precision: str = "tf32",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Launch a (B, H, S|N, D) attention forward on CUDA via the bindings.

    Parameters
    ----------
    q : torch.Tensor
        Queries ``(B, H, S, D)``.
    k : torch.Tensor
        Keys ``(B, H, N, D)``.
    v : torch.Tensor
        Values ``(B, H, N, D)``.
    scale : float
        Attention scale.
    kind : str
        ``"sdpa"`` or ``"lse"`` (which backend entry point).
    precision : str, optional
        Resolved fp32 precision name.

    Returns
    -------
    tuple of torch.Tensor
        ``(out, lse)`` with ``out`` in the input dtype and ``lse`` float32.
    """
    from physicsnemo_ops import _C

    _require_backend_dtype(q)
    _BHND_DEFS[kind].validate(spec(q), spec(k), spec(v), scale)
    q, k, v = _prep4(q), _prep4(k), _prep4(v)
    batch, heads, n_q, dim_head = q.shape
    n_kv = k.shape[2]
    out, lse = _new_outputs(_BHND_DEFS[kind], q)
    stream = torch.cuda.current_stream(q.device).cuda_stream
    strides = (
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
    )
    if kind == "lse":
        ws_bytes = int(
            _C.attn_lse_reduce_workspace_size(batch, n_kv, heads, n_q, dim_head, q.device.index)
        )
        ws = torch.empty(max(ws_bytes, 1), dtype=torch.uint8, device=q.device)
        _C.attn_lse_reduce_fwd(
            out.data_ptr(),
            lse.data_ptr(),
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            batch,
            heads,
            n_q,
            n_kv,
            dim_head,
            float(scale),
            int(dtype_code(q.dtype)),
            ws.data_ptr(),
            ws_bytes,
            stream,
            *strides,
            q.device.index,
            precision=PRECISION_CODE[precision],
        )
    else:
        _C.attn_sdpa_fwd(
            out.data_ptr(),
            lse.data_ptr(),
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            batch,
            heads,
            n_q,
            n_kv,
            dim_head,
            float(scale),
            int(dtype_code(q.dtype)),
            stream,
            *strides,
            q.device.index,
            precision=PRECISION_CODE[precision],
        )
    return out, lse


def _apply_impl(
    kq: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    scale: float,
    want_lse: bool = False,
    precision: str = "tf32",
    key_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Launch the attn_apply forward on CUDA via the bindings.

    Parameters
    ----------
    kq : torch.Tensor
        Token-major queries ``(B, N, H, D)``.
    keys : torch.Tensor
        Keys ``(B, H, S, D)``; made contiguous if needed.
    values : torch.Tensor
        Values ``(B, H, S, D)``; made contiguous if needed.
    scale : float
        Attention scale.
    want_lse : bool, optional
        Also produce the fp32 token log-sum-exp (backward residual).
    precision : str, optional
        Resolved fp32 precision name.
    key_bias : torch.Tensor or None, optional
        Float32 ``(B or 1, H, S)`` additive logit bias.

    Returns
    -------
    tuple
        ``(out, lse)`` with ``lse`` None unless requested.
    """
    from physicsnemo_ops import _C

    _require_backend_dtype(kq)
    ATTN_APPLY.validate(
        spec(kq),
        spec(keys),
        spec(values),
        scale,
        key_bias=None if key_bias is None else spec(key_bias),
    )
    kq = _prep4(kq)
    batch, n, heads, dim_head = kq.shape
    # Strided keys/values pass through when the backend accepts them;
    # otherwise they are made contiguous.
    strided_ok = _backend_route("apply", kq.dtype, precision, dim_head) != "off"
    if strided_ok:
        keys, values = _prep4(keys), _prep4(values)
    else:
        keys, values = keys.contiguous(), values.contiguous()
    out_shape, out_dtype = ATTN_APPLY.abstract_eval(tuple(kq.shape), dtype_code(kq.dtype))
    out = kq.new_empty(out_shape, dtype=torch_dtype(out_dtype))
    # The (B, H, N) float32 log-sum-exp, only when the caller wants it.
    lse = kq.new_empty((batch, heads, n), dtype=torch.float32) if want_lse else None
    ws_bytes = int(_C.attn_apply_workspace_size(batch, n, heads))
    ws = torch.empty(max(ws_bytes, 1), dtype=torch.uint8, device=kq.device)
    kb_args: dict[str, int] = {}
    if key_bias is not None:
        kb = key_bias.to(torch.float32).expand(batch, heads, keys.shape[2])
        if kb.stride(-1) != 1:
            kb = kb.contiguous()
        kb_args = {"key_bias": kb.data_ptr(), "kb_bs": kb.stride(0), "kb_hs": kb.stride(1)}

    def launch(keys_t: torch.Tensor, values_t: torch.Tensor) -> None:
        """
        Enqueue the forward with the given key/value views.

        Parameters
        ----------
        keys_t : torch.Tensor
            Keys view ``(B, H, S, D)``.
        values_t : torch.Tensor
            Values view ``(B, H, S, D)``.
        """
        _C.attn_apply_fwd(
            out.data_ptr(),
            kq.data_ptr(),
            keys_t.data_ptr(),
            values_t.data_ptr(),
            batch,
            n,
            heads,
            keys_t.shape[2],
            dim_head,
            float(scale),
            int(dtype_code(kq.dtype)),
            torch.cuda.current_stream(kq.device).cuda_stream,
            kq.stride(0),
            kq.stride(1),
            kq.stride(2),
            lse.data_ptr() if lse is not None else 0,
            kq.device.index,
            keys_t.stride(0),
            keys_t.stride(1),
            keys_t.stride(2),
            values_t.stride(0),
            values_t.stride(1),
            values_t.stride(2),
            ws.data_ptr(),
            ws_bytes,
            precision=PRECISION_CODE[precision],
            **kb_args,
        )

    try:
        launch(keys, values)
    except ValueError:
        # The backend rejected the strided views: retry with contiguous copies.
        if keys.is_contiguous() and values.is_contiguous():
            raise
        launch(keys.contiguous(), values.contiguous())
    return out, lse


def _cpu_lse_reduce(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, kind: str = "lse"
):
    """
    Run the backend's deterministic CPU forward for (B, H, S|N, D) attention.

    Parameters
    ----------
    q : torch.Tensor
        Queries ``(B, H, S, D)``, float32/float64.
    k : torch.Tensor
        Keys ``(B, H, N, D)``.
    v : torch.Tensor
        Values ``(B, H, N, D)``.
    scale : float
        Attention scale.
    kind : str, optional
        ``"sdpa"`` or ``"lse"`` (which op's definition validates the call).

    Returns
    -------
    tuple of torch.Tensor
        ``(out, lse)`` with ``out`` in the input dtype and ``lse`` float32.
    """
    from physicsnemo_ops import _C

    _require_backend_dtype(q)
    _BHND_DEFS[kind].validate(spec(q), spec(k), spec(v), scale)
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    batch, heads, n_q, dim_head = q.shape
    n_kv = k.shape[2]
    out, lse = _new_outputs(_BHND_DEFS[kind], q)
    _C.attn_lse_reduce_fwd_cpu(
        out.data_ptr(),
        lse.data_ptr(),
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        batch,
        heads,
        n_q,
        n_kv,
        dim_head,
        float(scale),
        int(dtype_code(q.dtype)),
    )
    return out, lse


def _composite_vjp(forward, inputs, grad_out):
    """
    Compute gradients by differentiating the composite forward (exact at any order).

    Backwards run this when they are themselves differentiated
    (``create_graph=True``): the first-order backwards treat the saved
    output and LSE as constants, so only first derivatives are right.

    Parameters
    ----------
    forward : Callable
        ``forward(*inputs) -> out``, torch math.
    inputs : tuple of torch.Tensor
        The op's tensor inputs.
    grad_out : torch.Tensor
        Cotangent of ``out``.

    Returns
    -------
    tuple
        One gradient (or None) per input.
    """
    wrt = [x for x in inputs if x.requires_grad]
    if not wrt:
        return (None,) * len(inputs)
    grads = iter(torch.autograd.grad(forward(*inputs), wrt, grad_out, create_graph=True))
    return tuple(next(grads) if x.requires_grad else None for x in inputs)


def _sdpa_chunked_backward(q, k, v, out, lse, scale, grad_out, precision="tf32"):
    """
    Flash-style chunked backward for (B, H, *, D) attention.

    Probabilities are rebuilt per KV chunk from the saved LSE, so no
    ``(Nq, Nkv)`` matrix is ever materialized. All math runs in fp32; the
    ops are native and differentiable (double backward works).

    Parameters
    ----------
    q : torch.Tensor
        Queries ``(B, H, Nq, D)``.
    k : torch.Tensor
        Keys ``(B, H, Nkv, D)``.
    v : torch.Tensor
        Values ``(B, H, Nkv, D)``.
    out : torch.Tensor
        Forward output ``(B, H, Nq, D)``.
    lse : torch.Tensor
        Forward log-sum-exp ``(B, H, Nq)``, float32.
    scale : float
        Attention scale.
    grad_out : torch.Tensor
        Cotangent of ``out``.
    precision : str, optional
        Resolved fp32 GEMM precision (see :func:`_gemm`).

    Returns
    -------
    tuple of torch.Tensor
        ``(dq, dk, dv)`` in the input dtypes.
    """
    batch, heads, n_q, _ = q.shape
    n_kv = k.shape[2]
    # The two logit-shaped products run in fp32 (f64 for f64), as in the
    # forward: 16-bit logits would not match the saved lse. The products that
    # give dv and dq/dk run in the input dtype.
    acc = torch.promote_types(q.dtype, torch.float32)  # f64 stays f64
    q_acc, go_acc = q.to(acc), grad_out.to(acc)
    d_row = (go_acc * out.to(acc)).sum(-1)  # [B, H, Nq]
    dq = torch.zeros(q.shape, dtype=acc, device=q.device)
    # dk/dv slices are written exactly once: allocate them in the input
    # dtype.
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    chunk = max(128, min(n_kv, _CHUNK_ELEMS // max(1, batch * heads * n_q)))

    mm = functools.partial(_gemm, torch.matmul, precision=precision)

    for j0 in range(0, n_kv, chunk):
        j1 = min(n_kv, j0 + chunk)
        k_c = k[:, :, j0:j1]
        # In-place chunk algebra keeps at most two (Nq, chunk) fp32
        # buffers live.
        p32 = mm(q_acc, k_c.to(acc).transpose(-1, -2)).mul_(scale).sub_(lse[..., None]).exp_()
        p_c = p32.to(q.dtype)
        dv[:, :, j0:j1] = mm(p_c.transpose(-1, -2), grad_out)
        ds32 = (
            mm(go_acc, v[:, :, j0:j1].to(acc).transpose(-1, -2))
            .sub_(d_row[..., None])
            .mul_(p32)
            .mul_(scale)
        )
        del p32, p_c
        ds = ds32.to(q.dtype)
        del ds32
        dq += mm(ds, k_c)
        dk[:, :, j0:j1] = mm(ds.transpose(-1, -2), q)
        del ds, k_c
    return dq.to(q.dtype), dk, dv


def _backend_sdpa_backward(q, k, v, out, lse, scale, grad_out, precision="tf32"):
    """
    Deterministic first-order backward on the backend.

    Parameters
    ----------
    q : torch.Tensor
        Queries ``(B, H, Nq, D)``.
    k : torch.Tensor
        Keys ``(B, H, Nkv, D)``.
    v : torch.Tensor
        Values ``(B, H, Nkv, D)``.
    out : torch.Tensor
        Forward output.
    lse : torch.Tensor
        Forward log-sum-exp ``(B, H, Nq)``, float32.
    scale : float
        Attention scale.
    grad_out : torch.Tensor
        Cotangent of ``out``.
    precision : str, optional
        Resolved fp32 precision name.

    Returns
    -------
    tuple of torch.Tensor
        ``(dq, dk, dv)`` in the input dtypes.
    """
    from physicsnemo_ops import _C

    q, k, v = _prep4(q), _prep4(k), _prep4(v)
    if grad_out.stride(-1) != 1:
        grad_out = grad_out.contiguous()
    if out.stride(-1) != 1:
        out = out.contiguous()
    batch, heads, n_q, dim_head = q.shape
    n_kv = k.shape[2]
    stream = torch.cuda.current_stream(q.device).cuda_stream
    code = int(dtype_code(q.dtype))
    dq = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    dk = torch.empty(k.shape, dtype=k.dtype, device=k.device)
    dv = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    ws_bytes = int(
        _C.attn_sdpa_bwd_workspace_size(batch, heads, n_q, n_kv, dim_head, code, q.device.index)
    )
    ws = torch.empty(max(ws_bytes, 1), dtype=torch.uint8, device=q.device)
    _C.attn_sdpa_bwd(
        dq.data_ptr(),
        dk.data_ptr(),
        dv.data_ptr(),
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        grad_out.data_ptr(),
        out.data_ptr(),
        lse.data_ptr(),
        batch,
        heads,
        n_q,
        n_kv,
        dim_head,
        float(scale),
        code,
        stream,
        ws.data_ptr(),
        ws_bytes,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        grad_out.stride(0),
        grad_out.stride(1),
        grad_out.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        q.device.index,
        precision=PRECISION_CODE[precision],
    )
    return dq, dk, dv


def _lse_reduce_backend_backward(
    q,
    k,
    v,
    out,
    lse,
    scale,
    grad_out,
    precision,
    *,
    sum_kv: bool = False,
    dk_out: torch.Tensor | None = None,
):
    """
    Deterministic backend backward of ``attn_lse_reduce``.

    When ``q`` is a batch-expanded view (0 batch stride), the batch-summed
    dq is returned in slot 0 of an otherwise-zero ``(B, ...)`` tensor, so
    ``expand``'s backward (a sum over the batch) reproduces it.

    Parameters
    ----------
    q : torch.Tensor
        Queries ``(B, H, S, D)``; the batch stride may be 0.
    k : torch.Tensor
        Keys ``(B, H, N, D)``.
    v : torch.Tensor
        Values ``(B, H, N, D)``.
    out : torch.Tensor
        Forward output ``(B, H, S, D)``.
    lse : torch.Tensor
        Forward log-sum-exp ``(B, H, S)``, float32.
    scale : float
        Attention scale.
    grad_out : torch.Tensor
        Cotangent of ``out``.
    precision : str
        Resolved fp32 precision name.
    sum_kv : bool, optional
        When True (``k`` and ``v`` share storage), write ``dk + dv`` into ``dk``
        and return ``dv`` as None.
    dk_out : torch.Tensor or None, optional
        Pre-allocated ``dk`` buffer to accumulate into in-place (``accum_dk``).

    Returns
    -------
    tuple of torch.Tensor
        ``(dq, dk, dv)`` in the input dtypes (``dv`` is None when ``sum_kv``).

    Raises
    ------
    ValueError
        When the backend does not serve the shape or dtype (the caller
        falls back to the next route).
    """
    from physicsnemo_ops import _C

    q, k, v = _prep4(q), _prep4(k), _prep4(v)
    grad_out = _prep4(grad_out)
    batch, heads, n_q, dim_head = q.shape
    n_kv = k.shape[2]
    reduce_batch = q.stride(0) == 0 and batch > 1
    code = int(dtype_code(q.dtype))
    ws_bytes = int(
        _C.attn_lse_reduce_bwd_workspace_size(
            batch, n_kv, heads, n_q, dim_head, code, reduce_batch, q.device.index
        )
    )
    # When the backend does not serve the call, the launch below raises the
    # ValueError.
    ws = torch.empty(ws_bytes, dtype=torch.uint8, device=q.device)
    dq_shape = (heads, n_q, dim_head) if reduce_batch else tuple(q.shape)
    dq32 = torch.empty(dq_shape, dtype=torch.float32, device=q.device)
    accum_dk = dk_out is not None
    dk = dk_out if dk_out is not None else _empty_layout(k, _token_major(k))
    dv = None if sum_kv else _empty_layout(v, _token_major(v))
    _C.attn_lse_reduce_bwd(
        dq32.data_ptr(),
        dk.data_ptr(),
        0 if dv is None else dv.data_ptr(),
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        out.data_ptr(),
        lse.data_ptr(),
        grad_out.data_ptr(),
        batch,
        heads,
        n_q,
        n_kv,
        dim_head,
        float(scale),
        code,
        ws.data_ptr(),
        ws_bytes,
        torch.cuda.current_stream(q.device).cuda_stream,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        grad_out.stride(0),
        grad_out.stride(1),
        grad_out.stride(2),
        dk.stride(0),
        dk.stride(1),
        dk.stride(2),
        -1 if dv is None else dv.stride(0),
        -1 if dv is None else dv.stride(1),
        -1 if dv is None else dv.stride(2),
        reduce_batch,
        q.device.index,
        precision=PRECISION_CODE[precision],
        accum_dk=accum_dk,
    )
    if reduce_batch:
        dq = torch.zeros(q.shape, dtype=q.dtype, device=q.device)
        dq[0] = dq32.to(q.dtype)
    else:
        dq = dq32.to(q.dtype)
    return dq, dk, dv


def _apply_backend_backward(kq, keys, values, out, lse, scale, grad_out, precision, key_bias=None):
    """
    Deterministic backend backward of ``attn_apply``.

    For a batch-expanded ``keys`` (0 batch stride) the batch-summed gradient
    is returned in slot 0 of a zero tensor, so ``expand``'s backward
    reproduces it.

    Parameters
    ----------
    kq : torch.Tensor
        Token-major queries ``(B, N, H, D)``.
    keys : torch.Tensor
        Keys ``(B, H, S, D)``; the batch stride may be 0.
    values : torch.Tensor
        Values ``(B, H, S, D)``.
    out : torch.Tensor
        Forward output ``(B, N, H, D)``.
    lse : torch.Tensor
        Forward log-sum-exp ``(B, H, N)``, float32.
    scale : float
        Attention scale.
    grad_out : torch.Tensor
        Cotangent of ``out``.
    precision : str
        Resolved fp32 precision name.
    key_bias : torch.Tensor or None, optional
        Forward logit bias ``(B or 1, H, S)``; when given, its gradient is
        returned as a fourth element.

    Returns
    -------
    tuple of torch.Tensor
        ``(dkq, dkeys, dvalues)`` in the input dtypes, plus ``dkey_bias``
        (key_bias' shape and dtype) when ``key_bias`` is given.

    Raises
    ------
    ValueError
        When the backend does not serve the shape or dtype.
    """
    from physicsnemo_ops import _C

    kq = _prep4(kq)
    keys, values = _prep4(keys), _prep4(values)
    grad_out = grad_out.contiguous()
    out = out.contiguous()
    batch, n, heads, dim_head = kq.shape
    n_keys = keys.shape[2]
    reduce_batch = keys.stride(0) == 0 and batch > 1
    code = int(dtype_code(kq.dtype))
    kb_args: dict[str, int] = {}
    dkb = None
    if key_bias is not None:
        kb = key_bias.to(torch.float32).expand(batch, heads, n_keys)
        # A (B, H, S) bias that is itself a batch-expanded view needs its
        # per-batch gradient, so it gets a real batch stride.
        if kb.stride(-1) != 1 or (key_bias.shape[0] != 1 and kb.stride(0) == 0):
            kb = kb.contiguous()
        shared = kb.stride(0) == 0 and batch > 1
        dkb = torch.empty(
            (1 if shared else batch, heads, n_keys), dtype=torch.float32, device=kq.device
        )
        kb_args = {
            "key_bias": kb.data_ptr(),
            "kb_bs": kb.stride(0),
            "kb_hs": kb.stride(1),
            "dkey_bias": dkb.data_ptr(),
        }
    ws_bytes = int(
        _C.attn_apply_bwd_workspace_size(
            batch, n, heads, n_keys, dim_head, kq.device.index, with_bias=dkb is not None
        )
    )
    if ws_bytes == 0:
        raise ValueError("attn_apply_bwd: the backend does not serve this shape")
    ws = torch.empty(ws_bytes, dtype=torch.uint8, device=kq.device)
    dkq = torch.empty(kq.shape, dtype=kq.dtype, device=kq.device)
    dkeys_shape = (heads, n_keys, dim_head) if reduce_batch else tuple(keys.shape)
    dkeys32 = torch.empty(dkeys_shape, dtype=torch.float32, device=kq.device)
    dvalues = torch.empty(values.shape, dtype=values.dtype, device=values.device)
    _C.attn_apply_bwd(
        dkq.data_ptr(),
        dkeys32.data_ptr(),
        dvalues.data_ptr(),
        kq.data_ptr(),
        keys.data_ptr(),
        values.data_ptr(),
        out.data_ptr(),
        lse.data_ptr(),
        grad_out.data_ptr(),
        batch,
        n,
        heads,
        n_keys,
        dim_head,
        float(scale),
        code,
        ws.data_ptr(),
        ws_bytes,
        torch.cuda.current_stream(kq.device).cuda_stream,
        kq.stride(0),
        kq.stride(1),
        kq.stride(2),
        keys.stride(0),
        keys.stride(1),
        keys.stride(2),
        values.stride(0),
        values.stride(1),
        values.stride(2),
        reduce_batch,
        kq.device.index,
        precision=PRECISION_CODE[precision],
        **kb_args,
    )
    if reduce_batch:
        dkeys = torch.zeros(keys.shape, dtype=keys.dtype, device=keys.device)
        dkeys[0] = dkeys32.to(keys.dtype)
    else:
        dkeys = dkeys32.to(keys.dtype)
    if key_bias is None or dkb is None:
        return dkq, dkeys, dvalues
    return dkq, dkeys, dvalues, dkb.to(key_bias.dtype)


def _lse_reduce_bwd_route(q: torch.Tensor, k: torch.Tensor, mode: str, precision: str) -> str:
    """
    Decide how the backend's ``attn_lse_reduce`` backward is tried.

    Parameters
    ----------
    q : torch.Tensor
        Saved queries.
    k : torch.Tensor
        Saved keys.
    mode : str
        The ``PNO_ATTN_BWD`` value.
    precision : str
        Resolved fp32 precision name.

    Returns
    -------
    str
        ``"forced"``, ``"auto"`` (the backend serves the call) or ``"off"``.
    """
    if not (q.is_cuda and mode == "backend"):
        return "off"
    return _backend_route("lse_reduce_bwd", q.dtype, precision, q.shape[-1], k.shape[2])


def _apply_bwd_route(
    kq: torch.Tensor,
    keys: torch.Tensor,
    mode: str,
    precision: str,
    key_bias: bool = False,
    scale: float = 1.0,
) -> str:
    """
    Decide how the backend's ``attn_apply`` backward is tried.

    Parameters
    ----------
    kq : torch.Tensor
        Saved token-major queries.
    keys : torch.Tensor
        Saved keys.
    mode : str
        The ``PNO_ATTN_BWD`` value.
    precision : str
        Resolved fp32 precision name.
    key_bias : bool, optional
        Whether the call carries a key bias.
    scale : float, optional
        Attention scale (used with a key bias).

    Returns
    -------
    str
        ``"forced"``, ``"auto"`` (the backend serves the call) or ``"off"``.
    """
    if not (kq.is_cuda and mode == "backend"):
        return "off"
    return _backend_route(
        "apply_bwd", kq.dtype, precision, kq.shape[-1], keys.shape[2], key_bias, scale
    )


def _aten_sdpa_forward(q, k, v, scale, precision):
    """
    Forward via aten's memory-efficient attention kernel, when it can serve the call.

    The native forwards' fast path on CUDA: same math and ``(out, lse)`` as
    the composite. Served at the precisions the aten backward is also used
    at (fp16 / bf16, or fp32 at ``"tf32"``); stricter fp32 precisions,
    other dtypes and devices return None for the composite.

    Parameters
    ----------
    q : torch.Tensor
        Queries ``(B, H, Nq, D)``.
    k : torch.Tensor
        Keys ``(B, H, Nkv, D)``.
    v : torch.Tensor
        Values ``(B, H, Nkv, D)``.
    scale : float
        Attention scale.
    precision : str
        Resolved fp32 precision name.

    Returns
    -------
    tuple of torch.Tensor or None
        ``(out, lse)``: ``out (B, H, Nq, D)`` with BNHD-permuted strides
        (contiguous when the keys are chunked), ``lse`` float32
        ``(B, H, Nq)``; None when the kernel cannot serve.
    """
    if not _aten_serves(q, k, v, precision):
        return None
    chunks = _kv_chunks(q, k)
    if chunks > 1:
        return _chunked_fused_attention(q, k, v, scale, chunks)
    return _fused_attention(q, k, v, scale)


def _aten_serves(q, k, v, precision) -> bool:
    """
    Whether aten's fused attention kernels serve a call (forward and backward).

    fp16 / bf16, or fp32 at ``"tf32"``, on CUDA with 16-byte-aligned rows.

    Parameters
    ----------
    q, k, v : torch.Tensor
        ``(B, H, Nq, D)`` queries and ``(B, H, Nkv, D)`` keys and values.
    precision : str
        Resolved fp32 precision name.

    Returns
    -------
    bool
        True when the memory-efficient kernel (at least) serves the call.
    """
    if not q.is_cuda or (q.dtype is torch.float32 and precision != "tf32"):
        return False
    # shortcut: dynamo cannot trace the SDPAParams check, so compiled graphs keep
    # the composite; use a static eligibility test if compiled speed matters.
    if torch.compiler.is_compiling():
        return False
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    # The kernel needs 16-byte-aligned rows; can_use_efficient_attention does not check.
    if not all(_aligned16(t) for t in (q, k, v)):
        return False
    params = torch.backends.cuda.SDPAParams(q, k, v, None, 0.0, False, False)
    return bool(torch.backends.cuda.can_use_efficient_attention(params, False))


def _fused_attention(q, k, v, scale):
    """
    One call of aten's flash kernel (16-bit, where it serves) or memory-efficient kernel.

    Flash is several times faster for few queries over many keys; both
    return the same ``(out, lse)``.

    Parameters
    ----------
    q, k, v : torch.Tensor
        ``(B, H, Nq, D)`` queries and ``(B, H, Nkv, D)`` keys and values.
    scale : float
        Attention scale.

    Returns
    -------
    tuple of torch.Tensor
        ``(out, lse)`` as ``_aten_sdpa_forward`` returns them.
    """
    if q.dtype in (torch.float16, torch.bfloat16):
        params = torch.backends.cuda.SDPAParams(q, k, v, None, 0.0, False, False)
        if torch.backends.cuda.can_use_flash_attention(params, False):
            out, lse = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, scale=scale)[:2]
            return out, lse
    out, lse, _, _ = torch.ops.aten._scaled_dot_product_efficient_attention(
        q, k, v, None, True, scale=scale
    )
    return out, lse[..., : q.shape[2]].contiguous()  # the kernel pads the LSE to 32 rows


# Few queries over many keys: the kernel parallelizes over B * H * ceil(Nq / 64)
# blocks only, so the keys are split into chunks run as extra batch or head
# rows and merged by their log-sum-exp (as physicsnemo's chunked SDPA does).
_MIN_CHUNK = 2048  # fewest keys per chunk
_MAX_CHUNKED_QUERIES = 256  # most queries for which chunking pays


@functools.cache
def _sm_count(device_index: int) -> int:
    """
    Return the SM count of a CUDA device.

    Parameters
    ----------
    device_index : int
        CUDA device index.

    Returns
    -------
    int
        The multiprocessor count.
    """
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


def _kv_chunks(q: torch.Tensor, k: torch.Tensor) -> int:
    """
    Choose how many chunks to split the keys of an attention call into.

    About one block per SM (``ceil(SMs / (B * H))`` chunks), each chunk at
    least ``_MIN_CHUNK`` keys, snapped to the closest divisor of the key count
    within a factor of two so no tail call is needed.

    Parameters
    ----------
    q : torch.Tensor
        Queries ``(B, H, Nq, D)`` (CUDA).
    k : torch.Tensor
        Keys ``(B, H, Nkv, D)``.

    Returns
    -------
    int
        The chunk count; 1 runs the call unchunked.
    """
    batch, heads, n_q, _ = q.shape
    n_kv = k.shape[2]
    if n_q > _MAX_CHUNKED_QUERIES or n_kv < max(4 * n_q, 2 * _MIN_CHUNK):
        return 1
    want = min(-(-_sm_count(q.device.index) // (batch * heads)), n_kv // _MIN_CHUNK)
    if want <= 1 or n_kv % want == 0:
        return max(want, 1)
    divisors = [
        c for c in range(max(2, want // 2), min(n_kv // _MIN_CHUNK, 2 * want) + 1) if n_kv % c == 0
    ]
    return min(divisors, key=lambda c: (abs(c - want), c)) if divisors else want


def _chunked_fused_attention(q, k, v, scale, chunks):
    """
    ``_fused_attention`` with the keys split into ``chunks`` and merged by LSE.

    The chunks are folded into the batch axis for token-major keys (the
    ``(B, H, N, D)`` view of ``(B, N, H, D)`` features, a free view) and into
    the head axis otherwise. Keys left over by an uneven split run in one more
    call and join the merge. The result equals one unchunked call up to
    rounding, so the unchunked backward applies.

    Parameters
    ----------
    q, k, v : torch.Tensor
        ``(B, H, Nq, D)`` queries and ``(B, H, Nkv, D)`` keys and values.
    scale : float
        Attention scale.
    chunks : int
        Number of chunks (> 1).

    Returns
    -------
    tuple of torch.Tensor
        ``(out, lse)``: ``out (B, H, Nq, D)`` contiguous in the input dtype,
        ``lse`` float32 ``(B, H, Nq)``.
    """
    batch, heads, n_q, dim = q.shape
    n_kv = k.shape[2]
    size = n_kv // chunks
    main = size * chunks
    # Token-major keys (rows strided by H * D) split freely along the batch axis.
    by_batch = k.stride(2) > k.stride(1)

    k_u = k[:, :, :main].unflatten(2, (chunks, size))
    v_u = v[:, :, :main].unflatten(2, (chunks, size))
    if by_batch:
        q_c = (
            q.unsqueeze(1)
            .expand(batch, chunks, heads, n_q, dim)
            .reshape(batch * chunks, heads, n_q, dim)
        )
        k_c = k_u.transpose(1, 2).reshape(batch * chunks, heads, size, k.shape[-1])
        v_c = v_u.transpose(1, 2).reshape(batch * chunks, heads, size, v.shape[-1])
    else:
        q_c = (
            q.unsqueeze(2)
            .expand(batch, heads, chunks, n_q, dim)
            .reshape(batch, heads * chunks, n_q, dim)
        )
        k_c = k_u.reshape(batch, heads * chunks, size, k.shape[-1])
        v_c = v_u.reshape(batch, heads * chunks, size, v.shape[-1])
    out_c, lse_c = _fused_attention(q_c, k_c, v_c, scale)
    if by_batch:  # -> (B, H, C, Nq, ...)
        out_c = out_c.unflatten(0, (batch, chunks)).transpose(1, 2)
        lse_c = lse_c.unflatten(0, (batch, chunks)).transpose(1, 2)
    else:
        out_c = out_c.unflatten(1, (heads, chunks))
        lse_c = lse_c.unflatten(1, (heads, chunks))
    if main < n_kv:
        kt = k[:, :, main:]
        vt = v[:, :, main:]
        out_t, lse_t = _fused_attention(
            q,
            kt if _aligned16(kt) else kt.contiguous(),
            vt if _aligned16(vt) else vt.contiguous(),
            scale,
        )
        out_c = torch.cat([out_c, out_t.unsqueeze(2)], dim=2)
        lse_c = torch.cat([lse_c, lse_t.unsqueeze(2)], dim=2)
    lse = torch.logsumexp(lse_c, dim=2)
    weights = torch.exp(lse_c - lse.unsqueeze(2)).unsqueeze(-1)
    out = (out_c.float() * weights).sum(dim=2).to(q.dtype)
    return out, lse


def _aligned16(t: torch.Tensor) -> bool:
    """
    Report whether a tensor's rows are 16-byte aligned (unit last stride).

    Parameters
    ----------
    t : torch.Tensor
        An attention operand.

    Returns
    -------
    bool
        True when the base pointer and every non-last stride are 16-byte multiples.
    """
    size = t.element_size()
    return (
        t.stride(-1) == 1
        and t.data_ptr() % 16 == 0
        and all(s * size % 16 == 0 for s in t.stride()[:-1])
    )


def _aten_sdpa_backward(q, k, v, out, lse, scale, grad_out):
    """
    Backward via aten's flash (16-bit, where it serves) or memory-efficient kernel.

    The kernels accept an external ``(out, lse)`` pair but expect ``out``
    with the BNHD-permuted strides their own forwards produce; the
    memory-efficient one also wants the LSE padded to a multiple of 32 rows.

    Parameters
    ----------
    q : torch.Tensor
        Queries ``(B, H, Nq, D)``.
    k : torch.Tensor
        Keys ``(B, H, Nkv, D)``.
    v : torch.Tensor
        Values ``(B, H, Nkv, D)``.
    out : torch.Tensor
        Forward output.
    lse : torch.Tensor
        Forward log-sum-exp ``(B, H, Nq)``, float32.
    scale : float
        Attention scale.
    grad_out : torch.Tensor
        Cotangent of ``out``.

    Returns
    -------
    tuple of torch.Tensor
        ``(dq, dk, dv)``.
    """
    out_p = out.transpose(1, 2).contiguous().transpose(1, 2)
    n_q = q.shape[2]
    if q.dtype in (torch.float16, torch.bfloat16):
        qf = q if _aligned16(q) else q.contiguous()
        kf = k if _aligned16(k) else k.contiguous()
        vf = v if _aligned16(v) else v.contiguous()
        params = torch.backends.cuda.SDPAParams(qf, kf, vf, None, 0.0, False, False)
        if torch.backends.cuda.can_use_flash_attention(params, False):
            # Flash's backward splits the keys across blocks: far faster for
            # few queries over many keys. The philox state is unused (no dropout).
            rng = torch.empty((), dtype=torch.long, device=q.device)
            dq, dk, dv = torch.ops.aten._scaled_dot_product_flash_attention_backward(
                grad_out.contiguous(),
                qf,
                kf,
                vf,
                out_p,
                lse,
                None,
                None,
                n_q,
                k.shape[2],
                0.0,
                False,
                rng,
                rng,
                scale=scale,
            )
            return dq, dk, dv
    if n_q % 32:
        lse = torch.nn.functional.pad(lse, (0, 32 - n_q % 32))
    seed = torch.empty((), dtype=torch.long, device=q.device)
    off = torch.empty((), dtype=torch.long, device=q.device)
    dq, dk, dv, _ = torch.ops.aten._scaled_dot_product_efficient_attention_backward(
        grad_out.contiguous(),
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        None,
        out_p,
        lse,
        seed,
        off,
        0.0,
        [True, True, True, False],
        False,
        scale=scale,
    )
    return dq, dk, dv


def _merge_batch(t: torch.Tensor, dim: int | None, bsz: int) -> torch.Tensor:
    """
    Fold a vmapped axis into the op's leading batch dimension.

    Parameters
    ----------
    t : torch.Tensor
        Operand, with or without a mapped axis.
    dim : int or None
        Mapped axis position, or None when unbatched (broadcast).
    bsz : int
        Mapped axis size.

    Returns
    -------
    torch.Tensor
        Tensor reshaped to ``(bsz * B, ...)``.
    """
    if dim is None:
        t = t.unsqueeze(0).expand(bsz, *t.shape)
    else:
        t = t.movedim(dim, 0)
    return t.reshape(bsz * t.shape[1], *t.shape[2:]).contiguous()


# ---------------------------------------------------------------------------
# attn_sdpa and attn_lse_reduce: same math and contract.
# ---------------------------------------------------------------------------


def _make_bhnd_op(name: str, kind: str):
    """
    Build the custom op for a (B, H, S|N, D) attention forward.

    Parameters
    ----------
    name : str
        Registered op name (``physicsnemo_ops::<name>``).
    kind : str
        ``"sdpa"`` or ``"lse"`` (which backend entry point).

    Returns
    -------
    torch._library.custom_ops.CustomOpDef
        The registered custom op returning ``(out, lse)``.
    """

    @torch.library.custom_op(f"physicsnemo_ops::{name}", mutates_args=(), device_types="cuda")
    def _op(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, precision: str = "tf32"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Run the CUDA forward (custom-op entry point).

        Parameters
        ----------
        q : torch.Tensor
            Queries ``(B, H, S, D)``.
        k : torch.Tensor
            Keys ``(B, H, N, D)``.
        v : torch.Tensor
            Values ``(B, H, N, D)``.
        scale : float
            Attention scale.
        precision : str, optional
            Resolved fp32 precision name (a trace-time constant).

        Returns
        -------
        tuple of torch.Tensor
            ``(out, lse)``.
        """
        out, lse = _BHND_IMPLS[kind](q, k, v, scale, precision)
        return out, lse

    @_op.register_kernel("cpu")
    def _(q, k, v, scale, precision="tf32"):
        out, lse = _BHND_IMPLS[kind](q, k, v, scale, precision)
        return out, lse

    @_op.register_fake
    def _(q, k, v, scale, precision="tf32"):
        return _new_outputs(_BHND_DEFS[kind], q)

    def _route_backward(q, k, v, out, lse, scale, grad_out, precision_in):
        """
        Pick and run the backward (backend, aten, or chunked composite).

        Parameters
        ----------
        q, k, v, out, lse : torch.Tensor
            Forward inputs and outputs.
        scale : float
            Attention scale.
        grad_out : torch.Tensor
            Cotangent of ``out``.
        precision_in : str
            The forward's resolved precision.

        Returns
        -------
        tuple of torch.Tensor
            ``(dq, dk, dv)``.
        """
        bwd_op = "sdpa_bwd" if kind == "sdpa" else "lse_reduce_bwd"
        precision, strict = backward_policy(
            bwd_op, q.dtype is torch.float32, precision_in, q.is_cuda
        )
        tc_ok = q.dtype is not torch.float32 or precision == "tf32"
        # Backward routing (PNO_ATTN_BWD overrides): the backend's backward
        # when it serves the call, then aten's memory-efficient backward,
        # then the chunked composite at the resolved
        # precision (traceable, double-differentiable; the terminal fallback).
        mode = attention_backward()
        fused = _lse_reduce_bwd_route(q, k, mode, precision) if kind == "lse" else "off"
        if fused == "forced":
            dq, dk, dv = _lse_reduce_backend_backward(q, k, v, out, lse, scale, grad_out, precision)
            return dq, dk, dv
        if fused == "auto":
            try:
                dq, dk, dv = _lse_reduce_backend_backward(
                    q, k, v, out, lse, scale, grad_out, precision
                )
                return dq, dk, dv
            except ValueError:
                # Not served by the backend: try the next route.
                pass
        if q.is_cuda and tc_ok and mode == "backend" and _bwd_served(q, k.shape[2]):
            try:
                dq, dk, dv = _backend_sdpa_backward(q, k, v, out, lse, scale, grad_out, precision)
                return dq, dk, dv
            except ValueError:
                if strict:
                    raise
        if strict:
            raise no_tensor_kernel(bwd_op)
        if q.is_cuda and tc_ok and mode in ("backend", "aten"):
            try:
                dq, dk, dv = _aten_sdpa_backward(q, k, v, out, lse, scale, grad_out)
                return dq, dk, dv
            except (RuntimeError, AttributeError, TypeError):
                pass
        dq, dk, dv = _sdpa_chunked_backward(q, k, v, out, lse, scale, grad_out, precision)
        return dq, dk, dv

    @torch.library.custom_op(f"physicsnemo_ops::{name}_backward", mutates_args=())
    def _bwd_op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        grad_out: torch.Tensor,
        scale: float,
        precision: str,
        k_bnhd: bool = False,
        v_bnhd: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        First-order backward as one opaque op (compile keeps the backend route).

        Parameters
        ----------
        q, k, v, out, lse : torch.Tensor
            Forward inputs and outputs.
        grad_out : torch.Tensor
            Cotangent of ``out``.
        scale : float
            Attention scale.
        precision : str
            The forward's resolved precision.
        k_bnhd, v_bnhd : bool, optional
            Return ``dk`` / ``dv`` token-major (``_token_major``) instead of
            contiguous. Fixed when the forward is traced, from the forward's
            ``k`` / ``v``: a compiled graph may hand this op other strides.

        Returns
        -------
        tuple of torch.Tensor
            ``(dq, dk, dv)``: ``dq`` contiguous, ``dk`` / ``dv`` as asked.
        """
        dq, dk, dv = _route_backward(q, k, v, out, lse, scale, grad_out.contiguous(), precision)
        # fresh_outputs makes each result contiguous: hand it dk / dv in
        # token-major order (contiguous then) and transpose back.
        flips = (k_bnhd, v_bnhd)
        dk, dv = _to_layout(dk, flips[0]), _to_layout(dv, flips[1])
        dq, dk, dv = fresh_outputs(
            (dq, dk.transpose(1, 2) if flips[0] else dk, dv.transpose(1, 2) if flips[1] else dv),
            (q, k, v, out, lse, grad_out),
        )
        return (
            dq,
            dk.transpose(1, 2) if flips[0] else dk,
            dv.transpose(1, 2) if flips[1] else dv,
        )

    @_bwd_op.register_fake
    def _(q, k, v, out, lse, grad_out, scale, precision, k_bnhd=False, v_bnhd=False):
        return q.new_empty(q.shape), _empty_layout(k, k_bnhd), _empty_layout(v, v_bnhd)

    def _setup(ctx, inputs, output) -> None:
        """
        Save residuals for the chunked backward.

        Parameters
        ----------
        ctx : torch.autograd.function.FunctionCtx
            Autograd context.
        inputs : tuple
            Forward inputs ``(q, k, v, scale, precision)``.
        output : tuple
            Forward outputs ``(out, lse)``.
        """
        q, k, v, scale, precision = inputs
        out, lse = output
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.scale = scale
        ctx.precision = precision
        ctx.bnhd = (_token_major(k), _token_major(v))
        # LSE is not a differentiable output; with materialized grads off its
        # cotangent arrives as None instead of a zeros tensor.
        ctx.mark_non_differentiable(lse)
        ctx.set_materialize_grads(False)

    def _backward(ctx, grad_out, grad_lse):
        """
        Chunked-recompute backward; the LSE output is non-differentiable.

        Parameters
        ----------
        ctx : torch.autograd.function.FunctionCtx
            Context populated by ``_setup``.
        grad_out : torch.Tensor
            Cotangent of ``out``.
        grad_lse : torch.Tensor or None
            Cotangent of ``lse`` (must be unused).

        Returns
        -------
        tuple
            Gradients for ``(q, k, v, scale, precision)``.
        """
        if grad_lse is not None:
            raise NotImplementedError(f"{name}: the lse output is non-differentiable")
        if grad_out is None:
            return None, None, None, None, None
        q, k, v, out, lse = ctx.saved_tensors
        if torch.is_grad_enabled():  # double backward
            dq, dk, dv = _composite_vjp(
                lambda *qkv: _BHND_IMPLS[kind].get("native").fn(*qkv, ctx.scale, ctx.precision)[0],
                (q, k, v),
                grad_out,
            )
            return dq, dk, dv, None, None
        dq, dk, dv = _bwd_op(
            q, k, v, out, lse, grad_out, float(ctx.scale), ctx.precision, *ctx.bnhd
        )
        return dq, dk, dv, None, None

    _op.register_autograd(_backward, setup_context=_setup)

    @_op.register_vmap
    def _(info, in_dims, q, k, v, scale, precision="tf32"):
        """Vmap rule: fold the mapped axis into the batch dimension."""
        q_dim, k_dim, v_dim = tuple(in_dims)[:3]
        bsz = info.batch_size
        batch = (q if q_dim is None else q.movedim(q_dim, 0)[0]).shape[0]
        out, lse = _op(
            _merge_batch(q, q_dim, bsz),
            _merge_batch(k, k_dim, bsz),
            _merge_batch(v, v_dim, bsz),
            scale,
            precision,
        )
        return (
            out.unflatten(0, (bsz, batch)),
            lse.unflatten(0, (bsz, batch)),
        ), (0, 0)

    _op._route_backward = _route_backward  # type: ignore[attr-defined]
    return _op


def _backend_supports(q, *_args) -> bool:
    """
    Report whether the compiled backend serves an attention call.

    Parameters
    ----------
    q : torch.Tensor
        Queries (dtype and device decide).
    *_args : Any
        The other operands (unused).

    Returns
    -------
    bool
        The backend is in use and serves the dtype on the device.
    """
    return _backend.enabled() and backend_serves(dtype_code(q.dtype), q.is_cuda)


def _register_bhnd(kind: str) -> Dispatch:
    """
    Build the implementation table of a (B, H, S|N, D) attention forward.

    Parameters
    ----------
    kind : str
        ``"sdpa"`` or ``"lse"``.

    Returns
    -------
    Dispatch
        Backend and native (composite) implementations,
        each ``(q, k, v, scale, precision) -> (out, lse)``.
    """
    impls = Dispatch("attn_sdpa" if kind == "sdpa" else "attn_lse_reduce")

    @impls.register("backend", priority=30, supports=_backend_supports)
    def _(q, k, v, scale, precision="tf32"):
        if q.is_cuda:
            return _bhnd_impl(q, k, v, scale, kind, precision)
        return _cpu_lse_reduce(q, k, v, scale, kind)

    @impls.register("native", priority=10, inline=True)
    def _(q, k, v, scale, precision="tf32"):
        fused = _aten_sdpa_forward(q, k, v, scale, precision)
        if fused is not None:
            return fused[0].contiguous(), fused[1]
        out, lse = _apply_composite(q.transpose(1, 2), k, v, None, scale, precision)
        return out.transpose(1, 2).contiguous(), lse

    return impls


_BHND_IMPLS = {"sdpa": _register_bhnd("sdpa"), "lse": _register_bhnd("lse")}
attn_sdpa_impls = _BHND_IMPLS["sdpa"]
attn_lse_reduce_impls = _BHND_IMPLS["lse"]

_attn_sdpa_op = _make_bhnd_op("attn_sdpa", "sdpa")
_attn_lse_reduce_op = _make_bhnd_op("attn_lse_reduce", "lse")


def _bhnd_public(op, kind: str, q, k, v, scale, return_lse, precision):
    """
    Route a (B, H, S|N, D) attention call, with the dispatch fast path.

    Parameters
    ----------
    op : torch._library.custom_ops.CustomOpDef
        The registered custom op.
    kind : str
        ``"sdpa"`` or ``"lse"`` for the fast path.
    q : torch.Tensor
        Queries ``(B, H, S, D)``.
    k : torch.Tensor
        Keys ``(B, H, N, D)``.
    v : torch.Tensor
        Values ``(B, H, N, D)``.
    scale : float or None
        Attention scale; defaults to ``1 / sqrt(D)``.
    return_lse : bool
        Also return the fp32 log-sum-exp ``(B, H, S)``.
    precision : str
        Resolved fp32 precision name.

    Returns
    -------
    torch.Tensor or tuple
        ``out``, or ``(out, lse)`` when ``return_lse``.
    """
    if scale is None:
        scale = float(q.shape[-1]) ** -0.5
    scale = float(scale)
    _BHND_DEFS[kind].validate(spec(q), spec(k), spec(v), scale)
    args = (q, k, v, scale, precision)
    if torch.compiler.is_compiling():
        out, lse = traced_call(_BHND_IMPLS[kind], op, *args)
    elif _use_dispatcher(q, k, v):
        out, lse = op(*args)
    else:
        out, lse = _BHND_IMPLS[kind](*args)
    return (out, lse) if return_lse else out


def attn_sdpa(
    q: Float[torch.Tensor, "batch heads n_q dim"],
    k: Float[torch.Tensor, "batch heads n_kv dim"],
    v: Float[torch.Tensor, "batch heads n_kv dim"],
    *,
    scale: float | None = None,
    return_lse: bool = False,
    precision: PrecisionName | None = None,
    allow_tf32: bool | None = None,
):
    """
    Scaled dot-product attention: every query attends over every key.

    ``out[b, h, i] = softmax_j(q[b, h, i] . k[b, h, j] * scale) @ v[b, h, j]``.
    No mask, dropout or causal option. Use it for attention among a set of
    tokens of moderate size, such as slice tokens.

    Parameters
    ----------
    q : Float[torch.Tensor, "batch heads n_q dim"]
        Queries.
    k : Float[torch.Tensor, "batch heads n_kv dim"]
        Keys.
    v : Float[torch.Tensor, "batch heads n_kv dim"]
        Values.
    scale : float or None, optional
        Attention scale; defaults to ``1 / sqrt(dim)``.
    return_lse : bool, optional
        Also return the fp32 log-sum-exp ``(batch, heads, n_q)``
        (non-differentiable).
    precision : {"ieee", "tf32x3", "tf32"} or None, optional
        fp32 GEMM class (forward and backward). None follows the
        ``PNO_ATTN_ROUTE`` override, else ``"tf32"`` (torch's TF32 flags
        are ignored). 16-bit inputs are unaffected.
    allow_tf32 : bool or None, optional
        Alias: True -> ``"tf32"``, False -> ``"ieee"``; conflicting with
        ``precision`` raises ValueError.

    Returns
    -------
    torch.Tensor or tuple
        ``out``, or ``(out, lse)`` when ``return_lse``.

    Notes
    -----
    Runs on the backend when it serves the call; otherwise the composite
    path. fp32 under ``"tf32"`` (the default) may use tensor cores
    (``PNO_ATTN_ROUTE=sdpa=tensor`` requires that; ``=exact`` selects the
    exact route). ``PNO_ATTN_BWD=composite`` selects the composite backward,
    which is double-differentiable; the backend backward is deterministic
    and first-order only.
    """
    prec = _resolve("attn_sdpa", "sdpa", precision, allow_tf32)
    return _bhnd_public(_attn_sdpa_op, "sdpa", q, k, v, scale, return_lse, prec)


def attn_lse_reduce(
    q: Float[torch.Tensor, "batch heads n_q dim"],
    k: Float[torch.Tensor, "batch heads n_kv dim"],
    v: Float[torch.Tensor, "batch heads n_kv dim"],
    *,
    scale: float | None = None,
    return_lse: bool = False,
    precision: PrecisionName | None = None,
    allow_tf32: bool | None = None,
):
    """
    Attention that pools many tokens into a few query rows.

    The same math and arguments as ``attn_sdpa``. Use it when there are few
    queries and many keys and values: each query row becomes a weighted pool
    of all the tokens (the first step of FLARE).

    Parameters
    ----------
    q : Float[torch.Tensor, "batch heads n_q dim"]
        Queries.
    k : Float[torch.Tensor, "batch heads n_kv dim"]
        Keys.
    v : Float[torch.Tensor, "batch heads n_kv dim"]
        Values.
    scale : float or None, optional
        Attention scale; defaults to ``1 / sqrt(dim)``.
    return_lse : bool, optional
        Also return the fp32 log-sum-exp (non-differentiable).
    precision : {"ieee", "tf32x3", "tf32"} or None, optional
        fp32 GEMM class (forward and backward). None follows the
        ``PNO_ATTN_ROUTE`` override, else ``"tf32"`` (torch's TF32 flags
        are ignored). 16-bit inputs are unaffected.
    allow_tf32 : bool or None, optional
        Alias: True -> ``"tf32"``, False -> ``"ieee"``; conflicting with
        ``precision`` raises ValueError.

    Returns
    -------
    torch.Tensor or tuple
        ``out``, or ``(out, lse)`` when ``return_lse``.

    Notes
    -----
    Runs on the backend when it serves the call; otherwise the composite
    path. ``PNO_ATTN_ROUTE=lse_reduce=tensor`` (and ``lse_reduce_bwd=tensor``)
    requires the tensor-core route at precision ``"tf32"``; ``=exact`` keeps
    tensor cores off.
    """
    prec = _resolve("attn_lse_reduce", "lse_reduce", precision, allow_tf32)
    return _bhnd_public(_attn_lse_reduce_op, "lse", q, k, v, scale, return_lse, prec)


# ---------------------------------------------------------------------------
# attn_apply: per-token attention over a small key/value set (token-major).
# ---------------------------------------------------------------------------


@torch.library.custom_op("physicsnemo_ops::attn_apply", mutates_args=(), device_types="cuda")
def _attn_apply_op(
    kq: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    scale: float,
    precision: str = "tf32",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Apply per-token attention over a small key/value set (CUDA entry).

    Parameters
    ----------
    kq : torch.Tensor
        Token-major queries ``(B, N, H, D)``.
    keys : torch.Tensor
        Keys ``(B, H, S, D)``.
    values : torch.Tensor
        Values ``(B, H, S, D)``.
    scale : float
        Attention scale.
    precision : str, optional
        Resolved fp32 precision name (a trace-time constant).

    Returns
    -------
    tuple of torch.Tensor
        ``(out, lse)`` — ``out (B, N, H, D)`` in the input dtype, ``lse``
        the fp32 token log-sum-exp (backward/fold residual).
    """
    out, lse = attn_apply_impls(kq, keys, values, scale, precision)
    return out, lse


@_attn_apply_op.register_kernel("cpu")
def _(kq, keys, values, scale, precision="tf32"):
    """CPU kernel for ``physicsnemo_ops::attn_apply``."""
    out, lse = attn_apply_impls(kq, keys, values, scale, precision)
    return out, lse


attn_apply_impls = Dispatch("attn_apply")


@attn_apply_impls.register("backend", priority=30, supports=_backend_supports)
def _apply_backend(kq, keys, values, scale, precision="tf32"):
    """
    Run attn_apply on the compiled backend.

    Parameters
    ----------
    kq : torch.Tensor
        Token-major queries ``(B, N, H, D)``.
    keys, values : torch.Tensor
        ``(B, H, S, D)``.
    scale : float
        Attention scale.
    precision : str, optional
        Resolved fp32 precision name.

    Returns
    -------
    tuple of torch.Tensor
        ``(out, lse)``.
    """
    if kq.is_cuda:
        out, lse = _apply_impl(kq, keys, values, scale, want_lse=True, precision=precision)
        if lse is None:  # pragma: no cover - want_lse guarantees it
            raise AssertionError("attn_apply: lse missing")
        return out, lse
    return _apply_cpu(kq, keys, values, scale)


@attn_apply_impls.register("native", priority=10, inline=True)
def _apply_native(kq, keys, values, scale, precision="tf32"):
    """
    Run attn_apply as torch math (chunked over tokens).

    Parameters
    ----------
    kq : torch.Tensor
        Token-major queries ``(B, N, H, D)``.
    keys, values : torch.Tensor
        ``(B, H, S, D)``.
    scale : float
        Attention scale.
    precision : str, optional
        Resolved fp32 precision name.

    Returns
    -------
    tuple of torch.Tensor
        ``(out, lse)``.
    """
    fused = _aten_sdpa_forward(kq.transpose(1, 2), keys, values, scale, precision)
    if fused is not None:
        return fused[0].transpose(1, 2).contiguous(), fused[1]
    return _apply_composite(kq, keys, values, None, scale, precision)


def _apply_cpu(kq, keys, values, scale):
    """
    Run the backend's CPU forward for attn_apply.

    Parameters
    ----------
    kq : torch.Tensor
        Token-major queries ``(B, N, H, D)``, float32/float64.
    keys, values : torch.Tensor
        ``(B, H, S, D)``.
    scale : float
        Attention scale.

    Returns
    -------
    tuple of torch.Tensor
        ``(out, lse)``; the LSE comes from composite math (a residual only).
    """
    from physicsnemo_ops import _C

    _require_backend_dtype(kq)
    ATTN_APPLY.validate(spec(kq), spec(keys), spec(values), scale)
    kq, keys, values = kq.contiguous(), keys.contiguous(), values.contiguous()
    batch, n, heads, dim_head = kq.shape
    out = torch.empty_like(kq)
    _C.attn_apply_fwd_cpu(
        out.data_ptr(),
        kq.data_ptr(),
        keys.data_ptr(),
        values.data_ptr(),
        batch,
        n,
        heads,
        keys.shape[2],
        dim_head,
        float(scale),
        int(dtype_code(kq.dtype)),
    )
    # CPU LSE via composite math (used only as a residual).
    logits = torch.einsum("bnhd,bhsd->bnhs", kq.double(), keys.double()) * scale
    lse = torch.logsumexp(logits, dim=-1).permute(0, 2, 1).float().contiguous()
    return out, lse


@_attn_apply_op.register_fake
def _(kq, keys, values, scale, precision="tf32"):
    """Fake-tensor shape inference rule for torch.compile."""
    return _new_outputs(ATTN_APPLY, kq, return_lse=True)


def _apply_setup(ctx, inputs, output) -> None:
    """
    Save residuals for the attn_apply chunked backward.

    Parameters
    ----------
    ctx : torch.autograd.function.FunctionCtx
        Autograd context.
    inputs : tuple
        Forward inputs ``(kq, keys, values, scale, precision)``.
    output : tuple
        Forward outputs ``(out, lse)``.
    """
    kq, keys, values, scale, precision = inputs
    out, lse = output
    ctx.save_for_backward(kq, keys, values, out, lse)
    ctx.scale = scale
    ctx.precision = precision
    ctx.mark_non_differentiable(lse)
    ctx.set_materialize_grads(False)


def _apply_backward(ctx, grad_out, grad_lse):
    """
    Backward for attn_apply; the LSE output is non-differentiable.

    Parameters
    ----------
    ctx : torch.autograd.function.FunctionCtx
        Context populated by ``_apply_setup``.
    grad_out : torch.Tensor
        Cotangent of ``out (B, N, H, D)``.
    grad_lse : torch.Tensor or None
        Cotangent of the (non-differentiable) LSE output.

    Returns
    -------
    tuple
        Gradients for ``(kq, keys, values, scale, precision)``.
    """
    if grad_lse is not None:
        raise NotImplementedError("attn_apply: the lse output is non-differentiable")
    if grad_out is None:
        return None, None, None, None, None

    kq, keys, values, out, lse = ctx.saved_tensors
    scale = ctx.scale
    if torch.is_grad_enabled():  # double backward
        dkq, dkeys, dvalues = _composite_vjp(
            lambda *xs: _apply_native(*xs, scale, ctx.precision)[0], (kq, keys, values), grad_out
        )
        return dkq, dkeys, dvalues, None, None
    dkq, dkeys, dvalues = _apply_bwd_op(
        kq, keys, values, out, lse, grad_out, float(scale), ctx.precision
    )
    return dkq, dkeys, dvalues, None, None


def _aten_apply_backward(kq, keys, values, out, lse, scale, grad_out):
    """
    Run ``attn_apply`` backward via aten's fused kernel with tokens split into chunks.

    The kernel parallelizes its backward over key blocks, which are few
    here (the latents), so the tokens are split into chunks run as extra
    batch rows (a free view of the token-major tensors); every token row is
    independent, and the key and value gradients sum over the chunks. Tokens
    left over by an uneven split run in one more call.

    Parameters
    ----------
    kq : torch.Tensor
        Token-major queries ``(B, N, H, D)``.
    keys, values : torch.Tensor
        ``(B, H, S, D)``.
    out : torch.Tensor
        Forward output ``(B, N, H, D)``.
    lse : torch.Tensor
        Forward log-sum-exp ``(B, H, N)``, float32.
    scale : float
        Attention scale.
    grad_out : torch.Tensor
        Cotangent of ``out`` ``(B, N, H, D)``.

    Returns
    -------
    tuple of torch.Tensor
        ``(dkq, dkeys, dvalues)``: ``dkq`` contiguous ``(B, N, H, D)``.
    """
    batch, n, heads, dim = kq.shape
    n_keys = keys.shape[2]
    blocks = batch * heads * -(-n_keys // 128)  # backward blocks per chunk
    chunks = max(1, min(-(-2 * _sm_count(kq.device.index) // blocks), n // _MIN_CHUNK))
    size = n // chunks
    main = size * chunks

    lse_c = (
        lse[:, :, :main]
        .unflatten(2, (chunks, size))
        .transpose(1, 2)
        .reshape(batch * chunks, heads, size)
    )
    kq_c = kq[:, :main].reshape(batch * chunks, size, heads, dim).transpose(1, 2)
    out_c = out[:, :main].reshape(batch * chunks, size, heads, dim).transpose(1, 2)
    go_c = grad_out[:, :main].reshape(batch * chunks, size, heads, dim).transpose(1, 2)
    k_c = (
        keys.unsqueeze(1)
        .expand(batch, chunks, *keys.shape[1:])
        .reshape(batch * chunks, *keys.shape[1:])
    )
    v_c = (
        values.unsqueeze(1)
        .expand(batch, chunks, *values.shape[1:])
        .reshape(batch * chunks, *values.shape[1:])
    )
    dq, dk, dv = _aten_sdpa_backward(kq_c, k_c, v_c, out_c, lse_c, scale, go_c)
    dk = dk.unflatten(0, (batch, chunks)).float().sum(1)
    dv = dv.unflatten(0, (batch, chunks)).float().sum(1)
    dkq = torch.empty_like(kq, memory_format=torch.contiguous_format)
    dkq[:, :main] = dq.transpose(1, 2).reshape(batch, main, heads, dim)
    if main < n:
        kq_t, out_t, go_t = (
            x if _aligned16(x) else x.contiguous()
            for x in (
                kq[:, main:].transpose(1, 2),
                out[:, main:].transpose(1, 2),
                grad_out[:, main:].transpose(1, 2),
            )
        )
        dq_t, dk_t, dv_t = _aten_sdpa_backward(
            kq_t, keys, values, out_t, lse[:, :, main:].contiguous(), scale, go_t
        )
        dkq[:, main:] = dq_t.transpose(1, 2)
        dk += dk_t.float()
        dv += dv_t.float()
    return dkq, dk.to(keys.dtype), dv.to(values.dtype)


def _apply_route_backward(kq, keys, values, out, lse, scale, grad_out, precision_in):
    """
    Pick and run the attn_apply backward (backend or chunked composite).

    Parameters
    ----------
    kq, keys, values, out, lse : torch.Tensor
        Forward inputs and outputs.
    scale : float
        Attention scale.
    grad_out : torch.Tensor
        Cotangent of ``out``.
    precision_in : str
        The forward's resolved precision.

    Returns
    -------
    tuple of torch.Tensor
        ``(dkq, dkeys, dvalues)``.
    """
    precision, strict = backward_policy(
        "apply_bwd", kq.dtype is torch.float32, precision_in, kq.is_cuda
    )
    batch, n, heads, _ = kq.shape
    n_keys = keys.shape[2]
    mode = attention_backward()
    # Route 1: the backend's attn_apply backward.
    fused = _apply_bwd_route(kq, keys, mode, precision)
    if fused == "forced":
        dkq, dkeys, dvalues = _apply_backend_backward(
            kq, keys, values, out, lse, scale, grad_out, precision
        )
        return dkq, dkeys, dvalues
    if fused == "auto":
        try:
            dkq, dkeys, dvalues = _apply_backend_backward(
                kq, keys, values, out, lse, scale, grad_out, precision
            )
            return dkq, dkeys, dvalues
        except ValueError:  # not served by the backend: try the next route
            pass
    # Route 2: attn_apply is attn_sdpa on permuted views.
    if (
        kq.is_cuda
        and (kq.dtype is not torch.float32 or precision == "tf32")
        and mode == "backend"
        and _bwd_served(kq.permute(0, 2, 1, 3), n_keys)
    ):
        try:
            dq, dk, dv = _backend_sdpa_backward(
                kq.permute(0, 2, 1, 3),
                keys,
                values,
                out.permute(0, 2, 1, 3),
                lse,
                scale,
                grad_out.permute(0, 2, 1, 3).contiguous(),
                precision,
            )
            return dq.transpose(1, 2).contiguous(), dk, dv
        except ValueError:
            if strict:
                raise
    if strict:
        raise no_tensor_kernel("apply_bwd")
    # Route 3: aten's fused backward over query chunks.
    if (
        mode in ("backend", "aten")
        and n > 0
        and _aten_serves(kq.transpose(1, 2), keys, values, precision)
    ):
        try:
            return _aten_apply_backward(kq, keys, values, out, lse, scale, grad_out)
        except (RuntimeError, AttributeError, TypeError):
            pass
    # dkq slices are written exactly once: allocate in the input dtype;
    # dk/dv accumulate across chunks, so they stay fp32 (they are small).
    acc = torch.promote_types(kq.dtype, torch.float32)  # f64 stays f64
    dkq = torch.empty_like(kq)
    dk = torch.zeros(keys.shape, dtype=acc, device=keys.device)
    dv = torch.zeros(values.shape, dtype=acc, device=values.device)
    chunk = max(1024, min(n, _CHUNK_ELEMS // max(1, batch * heads * n_keys)))
    keys_acc, values_acc = keys.to(acc), values.to(acc)
    for t0 in range(0, n, chunk):
        t1 = min(n, t0 + chunk)
        kq_c = kq[:, t0:t1]
        go_c = grad_out[:, t0:t1]
        # The two logit-shaped products run in fp32 (f64 for f64), as in the
        # forward; the others in the input dtype at the resolved precision.
        p32 = torch.softmax(
            _einsum("bnhd,bhsd->bnhs", kq_c.to(acc), keys_acc, precision) * scale,
            dim=-1,
        )
        p_c = p32.to(kq.dtype)
        dv += _einsum("bnhs,bnhd->bhsd", p_c, go_c, precision).to(acc)
        ds32 = _einsum("bnhd,bhsd->bnhs", go_c.to(acc), values_acc, precision)
        ds32 = ds32.sub_((ds32 * p32).sum(-1, keepdim=True)).mul_(p32).mul_(scale)
        del p32, p_c
        ds = ds32.to(kq.dtype)
        del ds32
        dkq[:, t0:t1] = _einsum("bnhs,bhsd->bnhd", ds, keys, precision)
        dk += _einsum("bnhs,bnhd->bhsd", ds, kq_c, precision).to(acc)
        del ds, kq_c, go_c
    return dkq, dk.to(keys.dtype), dv.to(values.dtype)


@torch.library.custom_op("physicsnemo_ops::attn_apply_backward", mutates_args=())
def _apply_bwd_op(
    kq: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    grad_out: torch.Tensor,
    scale: float,
    precision: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    First-order attn_apply backward as one opaque op.

    Parameters
    ----------
    kq, keys, values, out, lse : torch.Tensor
        Forward inputs and outputs.
    grad_out : torch.Tensor
        Cotangent of ``out``.
    scale : float
        Attention scale.
    precision : str
        The forward's resolved precision.

    Returns
    -------
    tuple of torch.Tensor
        ``(dkq, dkeys, dvalues)``, contiguous.
    """
    grads = _apply_route_backward(
        kq, keys, values, out, lse, scale, grad_out.contiguous(), precision
    )
    dkq, dk, dv = fresh_outputs(grads, (kq, keys, values, out, lse, grad_out))
    return dkq, dk, dv


@_apply_bwd_op.register_fake
def _(kq, keys, values, out, lse, grad_out, scale, precision):
    """Fake-tensor shape inference rule for the backward op."""
    return kq.new_empty(kq.shape), keys.new_empty(keys.shape), values.new_empty(values.shape)


_attn_apply_op.register_autograd(_apply_backward, setup_context=_apply_setup)


@_attn_apply_op.register_vmap
def _(info, in_dims, kq, keys, values, scale, precision="tf32"):
    """Vmap rule: fold the mapped axis into the batch dimension."""
    kq_dim, k_dim, v_dim = tuple(in_dims)[:3]
    bsz = info.batch_size
    batch = (kq if kq_dim is None else kq.movedim(kq_dim, 0)[0]).shape[0]
    out, lse = _attn_apply_op(
        _merge_batch(kq, kq_dim, bsz),
        _merge_batch(keys, k_dim, bsz),
        _merge_batch(values, v_dim, bsz),
        scale,
        precision,
    )
    return (out.unflatten(0, (bsz, batch)), lse.unflatten(0, (bsz, batch))), (0, 0)


_BIAS_CHUNK = 32768  # batch x tokens per composite chunk: bounds the (B, c, H, S) temporaries


def _bias_logits(q, keys_f, kb, scale, precision):
    """
    Scaled logits of one token chunk plus the key bias.

    Parameters
    ----------
    q : torch.Tensor
        Token chunk ``(B, c, H, D)`` in the accumulation dtype.
    keys_f : torch.Tensor
        Keys ``(B, H, S, D)`` in the accumulation dtype.
    kb : torch.Tensor or None
        Key bias ``(B, H, S)`` in the accumulation dtype.
    scale : float
        Attention scale.
    precision : str
        Resolved fp32 GEMM precision (see :func:`_gemm`).

    Returns
    -------
    torch.Tensor
        Logits ``(B, c, H, S)``.
    """
    logits = _einsum("bnhd,bhsd->bnhs", q, keys_f, precision) * scale
    return logits if kb is None else logits + kb[:, None]


def _apply_composite(
    kq: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    key_bias: torch.Tensor | None,
    scale: float,
    precision: str = "tf32",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Composite forward of attn_apply (optionally with a key bias), chunked over tokens.

    GEMMs run in ``promote(dtype, f32)`` at the resolved precision, the
    softmax in that dtype.

    Parameters
    ----------
    kq : torch.Tensor
        Token-major queries ``(B, N, H, D)``.
    keys : torch.Tensor
        Keys ``(B, H, S, D)``.
    values : torch.Tensor
        Values ``(B, H, S, D)``.
    key_bias : torch.Tensor or None
        Additive logit bias ``(B or 1, H, S)``.
    scale : float
        Attention scale.
    precision : str, optional
        Resolved fp32 GEMM precision (see :func:`_gemm`).

    Returns
    -------
    tuple of torch.Tensor
        ``(out, lse)``: ``out (B, N, H, D)`` in the input dtype, ``lse``
        fp32 ``(B, H, N)``.
    """
    batch, n, heads, _ = kq.shape
    acc = torch.promote_types(kq.dtype, torch.float32)  # f64 stays f64
    keys_f, values_f = keys.to(acc), values.to(acc)
    n_keys = keys.shape[2]
    kb = None if key_bias is None else key_bias.to(acc).expand(batch, heads, n_keys)
    # Contiguous, as the fake rule promises (empty_like would keep a
    # transposed kq's layout).
    out, lse = _new_outputs(ATTN_APPLY, kq, return_lse=True)
    chunk = max(
        1, min(_BIAS_CHUNK // max(batch, 1), _CHUNK_ELEMS // max(batch * heads * n_keys, 1))
    )
    for n0 in range(0, n, chunk):
        n1 = min(n, n0 + chunk)
        logits = _bias_logits(kq[:, n0:n1].to(acc), keys_f, kb, scale, precision)
        lse_c = torch.logsumexp(logits, dim=-1)  # (B, c, H)
        p = torch.exp(logits - lse_c[..., None])
        out[:, n0:n1] = _einsum("bnhs,bhsd->bnhd", p, values_f, precision).to(kq.dtype)
        lse[:, :, n0:n1] = lse_c.permute(0, 2, 1).float()
    return out, lse


def _apply_bias_backward(kq, keys, values, key_bias, scale, grad_out, precision="tf32"):
    """
    Composite backward of attn_apply with a key bias, chunked over tokens.

    ``p`` is recomputed as a softmax of the logits in the accumulation dtype
    (not rebuilt from the saved fp32 LSE), and ``ds = p * (dp - sum(p * dp))``,
    so every term stays differentiable for double backward.

    Parameters
    ----------
    kq, keys, values, key_bias : torch.Tensor
        Forward inputs.
    scale : float
        Attention scale.
    grad_out : torch.Tensor
        Cotangent of ``out``.
    precision : str, optional
        Resolved fp32 GEMM precision (see :func:`_gemm`).

    Returns
    -------
    tuple of torch.Tensor
        ``(dkq, dkeys, dvalues, dkey_bias)`` in the inputs' dtypes / shapes.
    """
    batch, n, heads, dim = kq.shape
    n_keys = keys.shape[2]
    acc = torch.promote_types(kq.dtype, torch.float32)  # f64 stays f64
    keys_f, values_f = keys.to(acc), values.to(acc)
    kb = key_bias.to(acc).expand(batch, heads, n_keys)
    dkq = torch.empty_like(kq)
    dkeys = torch.zeros((batch, heads, n_keys, dim), dtype=acc, device=kq.device)
    dvalues = torch.zeros_like(dkeys)
    dbias = torch.zeros((batch, heads, n_keys), dtype=acc, device=kq.device)
    chunk = max(1, _BIAS_CHUNK // max(batch, 1))
    for n0 in range(0, n, chunk):
        n1 = min(n, n0 + chunk)
        q = kq[:, n0:n1].to(acc)
        g = grad_out[:, n0:n1].to(acc)
        p = torch.softmax(_bias_logits(q, keys_f, kb, scale, precision), dim=-1)
        dp = _einsum("bnhd,bhsd->bnhs", g, values_f, precision)
        ds = p * (dp - (p * dp).sum(-1, keepdim=True))
        dkq[:, n0:n1] = (_einsum("bnhs,bhsd->bnhd", ds, keys_f, precision) * scale).to(kq.dtype)
        dkeys += _einsum("bnhs,bnhd->bhsd", ds, q, precision) * scale
        dvalues += _einsum("bnhs,bnhd->bhsd", p, g, precision)
        dbias += ds.sum(1)
    if key_bias.shape[0] == 1 and batch > 1:
        dbias = dbias.sum(0, keepdim=True)
    return dkq, dkeys.to(keys.dtype), dvalues.to(values.dtype), dbias.to(key_bias.dtype)


@torch.library.custom_op("physicsnemo_ops::attn_apply_bias", mutates_args=())
def _attn_apply_bias_op(
    kq: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    key_bias: torch.Tensor,
    scale: float,
    precision: str = "tf32",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Apply per-token attention with an additive per-key logit bias (any device).

    Parameters
    ----------
    kq : torch.Tensor
        Token-major queries ``(B, N, H, D)``.
    keys : torch.Tensor
        Keys ``(B, H, S, D)``.
    values : torch.Tensor
        Values ``(B, H, S, D)``.
    key_bias : torch.Tensor
        Additive logit bias ``(B or 1, H, S)``.
    scale : float
        Attention scale.
    precision : str, optional
        Resolved fp32 precision name.

    Returns
    -------
    tuple of torch.Tensor
        ``(out, lse)`` as for ``attn_apply`` (lse includes the bias).
    """
    if (
        kq.is_cuda
        and _backend_route(
            "apply", kq.dtype, precision, kq.shape[-1], keys.shape[2], key_bias=True, scale=scale
        )
        != "off"
    ):
        try:
            out, lse = _apply_impl(
                kq, keys, values, scale, want_lse=True, precision=precision, key_bias=key_bias
            )
            if lse is not None:
                return out, lse
        except ValueError:
            if kq.is_cuda and attention_route("apply") == "tensor":
                raise
    if kq.is_cuda and attention_route("apply") == "tensor":
        raise no_tensor_kernel("apply")
    return _apply_composite(kq, keys, values, key_bias, scale, precision)


@_attn_apply_bias_op.register_fake
def _(kq, keys, values, key_bias, scale, precision="tf32"):
    """Fake-tensor shape inference rule for torch.compile."""
    return _new_outputs(ATTN_APPLY, kq, return_lse=True)


def _apply_bias_setup(ctx, inputs, output) -> None:
    """
    Save residuals for the key-bias backward.

    Parameters
    ----------
    ctx : torch.autograd.function.FunctionCtx
        Autograd context.
    inputs : tuple
        Forward inputs ``(kq, keys, values, key_bias, scale, precision)``.
    output : tuple
        Forward outputs ``(out, lse)``.
    """
    kq, keys, values, key_bias, scale, precision = inputs
    out, lse = output
    ctx.save_for_backward(kq, keys, values, key_bias, out, lse)
    ctx.scale = scale
    ctx.precision = precision
    ctx.mark_non_differentiable(lse)
    ctx.set_materialize_grads(False)


def _apply_bias_grad(ctx, grad_out, grad_lse):
    """
    Backward for attn_apply with a key bias.

    Parameters
    ----------
    ctx : torch.autograd.function.FunctionCtx
        Context populated by ``_apply_bias_setup``.
    grad_out : torch.Tensor or None
        Cotangent of ``out``.
    grad_lse : torch.Tensor or None
        Cotangent of the (non-differentiable) LSE output.

    Returns
    -------
    tuple
        Gradients for ``(kq, keys, values, key_bias, scale, precision)``.
    """
    if grad_lse is not None:
        raise NotImplementedError("attn_apply: the lse output is non-differentiable")
    if grad_out is None:
        return None, None, None, None, None, None
    kq, keys, values, key_bias, out, lse = ctx.saved_tensors
    if torch.is_grad_enabled():  # double backward: the differentiable composite
        dkq, dkeys, dvalues, dbias = _apply_bias_backward(
            kq, keys, values, key_bias, ctx.scale, grad_out, ctx.precision
        )
        return dkq, dkeys, dvalues, dbias, None, None
    dkq, dkeys, dvalues, dbias = _apply_bias_bwd_op(
        kq, keys, values, key_bias, out, lse, grad_out, float(ctx.scale), ctx.precision
    )
    return dkq, dkeys, dvalues, dbias, None, None


def _apply_bias_route_backward(kq, keys, values, key_bias, out, lse, scale, grad_out, precision_in):
    """
    Pick and run the key-bias backward (backend or composite).

    Parameters
    ----------
    kq, keys, values, key_bias, out, lse : torch.Tensor
        Forward inputs and outputs.
    scale : float
        Attention scale.
    grad_out : torch.Tensor
        Cotangent of ``out``.
    precision_in : str
        The forward's resolved precision.

    Returns
    -------
    tuple of torch.Tensor
        ``(dkq, dkeys, dvalues, dkey_bias)``.
    """
    precision, strict = backward_policy(
        "apply_bwd", kq.dtype is torch.float32, precision_in, kq.is_cuda
    )
    # The backend backward is first-order only; PNO_ATTN_BWD=composite selects
    # the double-differentiable composite.
    mode = attention_backward()
    if _apply_bwd_route(kq, keys, mode, precision, key_bias=True, scale=scale) != "off":
        try:
            dkq, dkeys, dvalues, dbias = _apply_backend_backward(
                kq, keys, values, out, lse, scale, grad_out, precision, key_bias=key_bias
            )
            return dkq, dkeys, dvalues, dbias
        except ValueError:
            if strict:
                raise
    if strict:
        raise no_tensor_kernel("apply_bwd")
    dkq, dkeys, dvalues, dbias = _apply_bias_backward(
        kq, keys, values, key_bias, scale, grad_out, precision
    )
    return dkq, dkeys, dvalues, dbias


@torch.library.custom_op("physicsnemo_ops::attn_apply_bias_backward", mutates_args=())
def _apply_bias_bwd_op(
    kq: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    key_bias: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    grad_out: torch.Tensor,
    scale: float,
    precision: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    First-order key-bias backward as one opaque op.

    Parameters
    ----------
    kq, keys, values, key_bias, out, lse : torch.Tensor
        Forward inputs and outputs.
    grad_out : torch.Tensor
        Cotangent of ``out``.
    scale : float
        Attention scale.
    precision : str
        The forward's resolved precision.

    Returns
    -------
    tuple of torch.Tensor
        ``(dkq, dkeys, dvalues, dkey_bias)``, contiguous.
    """
    grads = _apply_bias_route_backward(
        kq, keys, values, key_bias, out, lse, scale, grad_out.contiguous(), precision
    )
    dkq, dk, dv, db = fresh_outputs(grads, (kq, keys, values, key_bias, out, lse, grad_out))
    return dkq, dk, dv, db


@_apply_bias_bwd_op.register_fake
def _(kq, keys, values, key_bias, out, lse, grad_out, scale, precision):
    """Fake-tensor shape inference rule for the backward op."""
    return (
        kq.new_empty(kq.shape),
        keys.new_empty(keys.shape),
        values.new_empty(values.shape),
        key_bias.new_empty(key_bias.shape),
    )


_attn_apply_bias_op.register_autograd(_apply_bias_grad, setup_context=_apply_bias_setup)


def attn_apply(
    kq: Float[torch.Tensor, "batch n_tokens heads dim"],
    keys: Float[torch.Tensor, "batch heads n_keys dim"],
    values: Float[torch.Tensor, "batch heads n_keys dim"],
    *,
    scale: float | None = None,
    precision: PrecisionName | None = None,
    allow_tf32: bool | None = None,
    key_bias: Float[torch.Tensor, "batch heads n_keys"] | None = None,
) -> Float[torch.Tensor, "batch n_tokens heads dim"]:
    """
    Attention of every token over a small set of keys.

    ``out[b, n, h] = softmax_s(kq[b, n, h] . keys[b, h, s] * scale +
    key_bias[b, h, s]) @ values[b, h, s]``. The queries are token-major,
    ``(B, N, H, D)``; the keys and values are a small set per head. Use it to
    hand a few tokens back to many: the second step of FLARE and, with
    ``key_bias``, the slice decode of physics attention.

    Parameters
    ----------
    kq : Float[torch.Tensor, "batch n_tokens heads dim"]
        Token-major queries.
    keys : Float[torch.Tensor, "batch heads n_keys dim"]
        Keys.
    values : Float[torch.Tensor, "batch heads n_keys dim"]
        Values.
    scale : float or None, optional
        Attention scale; defaults to ``1 / sqrt(dim)``.
    precision : {"ieee", "tf32x3", "tf32"} or None, optional
        fp32 GEMM class (forward and backward). None follows the
        ``PNO_ATTN_ROUTE`` override, else ``"tf32"`` (torch's TF32 flags
        are ignored). 16-bit inputs are unaffected.
    allow_tf32 : bool or None, optional
        Alias: True -> ``"tf32"``, False -> ``"ieee"``; conflicting with
        ``precision`` raises ValueError.
    key_bias : Float[torch.Tensor, "batch heads n_keys"] or None, optional
        Additive logit bias per key, ``(B or 1, H, S)``, on the device of
        ``kq``: ``softmax_s(kq . keys * scale + key_bias)``. Differentiable.
        Runs on the backend when it serves the call; otherwise a composite
        with its GEMMs at ``precision``. The backend backward is first-order
        only; ``PNO_ATTN_BWD=composite`` selects the double-differentiable
        composite.

    Returns
    -------
    Float[torch.Tensor, "batch n_tokens heads dim"]
        Attention output in the input dtype.

    Notes
    -----
    Runs on the backend when it serves the call; otherwise the composite
    path. ``PNO_ATTN_ROUTE=apply=tensor`` (and ``apply_bwd=tensor``) requires
    the tensor-core route at precision ``"tf32"``. ``keys``/``values`` may
    be strided views.
    """
    prec = _resolve("attn_apply", "apply", precision, allow_tf32)
    if scale is None:
        scale = float(kq.shape[-1]) ** -0.5
    scale = float(scale)
    ATTN_APPLY.validate(
        spec(kq),
        spec(keys),
        spec(values),
        scale,
        key_bias=None if key_bias is None else spec(key_bias),
    )
    if key_bias is not None:
        biased, _ = _attn_apply_bias_op(kq, keys, values, key_bias, scale, prec)
        biased_out: torch.Tensor = biased
        return biased_out
    args = (kq, keys, values, scale, prec)
    if torch.compiler.is_compiling():
        out, _ = traced_call(attn_apply_impls, _attn_apply_op, *args)
    elif _use_dispatcher(kq, keys, values):
        out, _ = _attn_apply_op(*args)
    else:
        out, _ = attn_apply_impls(*args)
    result: torch.Tensor = out
    return result


def _lse_reduce_bwd_sum_kv(q, kv, out, lse, scale, grad_out, precision_in):
    """
    Run ``attn_lse_reduce`` backward for ``k is v``, returning ``(dq, dkv)``.

    Parameters
    ----------
    q, kv, out, lse : torch.Tensor
        Forward inputs (shared ``k == v``) and outputs.
    scale : float
        Attention scale.
    grad_out : torch.Tensor
        Cotangent of ``out``.
    precision_in : str
        The forward's resolved precision.

    Returns
    -------
    tuple of torch.Tensor
        ``(dq, dk + dv)`` in the input dtypes.
    """
    precision, strict = backward_policy(
        "lse_reduce_bwd", q.dtype is torch.float32, precision_in, q.is_cuda
    )
    mode = attention_backward()
    fused = _lse_reduce_bwd_route(q, kv, mode, precision)
    if fused in ("forced", "auto"):
        try:
            dq, dkv, _ = _lse_reduce_backend_backward(
                q, kv, kv, out, lse, scale, grad_out, precision, sum_kv=True
            )
            return dq, dkv
        except ValueError:
            if fused == "forced" or strict:
                raise
    dq, dk, dv = _attn_lse_reduce_op._route_backward(
        q, kv, kv, out, lse, scale, grad_out, precision_in
    )
    return dq, dk + dv


def _lse_reduce_bwd_accum_dk(q, k, v, out, lse, scale, grad_out, precision_in, dk_init):
    """
    Run ``attn_lse_reduce`` backward adding ``dk`` into ``dk_init`` (a fresh buffer).

    Parameters
    ----------
    q, k, v, out, lse : torch.Tensor
        Forward inputs and outputs.
    scale : float
        Attention scale.
    grad_out : torch.Tensor
        Cotangent of ``out``.
    precision_in : str
        The forward's resolved precision.
    dk_init : torch.Tensor
        Fresh ``(B, H, N, D)`` buffer to accumulate ``dk`` into.

    Returns
    -------
    tuple of torch.Tensor
        ``(dq, dk_init + dk, dv)`` in the input dtypes.
    """
    precision, strict = backward_policy(
        "lse_reduce_bwd", q.dtype is torch.float32, precision_in, q.is_cuda
    )
    mode = attention_backward()
    fused = _lse_reduce_bwd_route(q, k, mode, precision)
    if fused in ("forced", "auto"):
        try:
            dq, dk, dv = _lse_reduce_backend_backward(
                q, k, v, out, lse, scale, grad_out, precision, dk_out=dk_init
            )
            return dq, dk, dv
        except ValueError:
            if fused == "forced" or strict:
                raise
    dq, dk, dv = _attn_lse_reduce_op._route_backward(
        q, k, v, out, lse, scale, grad_out, precision_in
    )
    return dq, dk_init + dk, dv


# Re-exported last: the FLARE module imports the ops defined above. The
# ``flare_attention`` submodule stays importable by its full dotted path.
from .flare_attention import flare_attention

__all__ = ["attn_apply", "attn_lse_reduce", "attn_sdpa", "flare_attention"]
