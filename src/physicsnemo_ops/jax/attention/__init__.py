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
JAX frontends for the attention family.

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

``attn_sdpa``, ``attn_lse_reduce``, and ``attn_apply`` are jit-compatible
(``jax.ffi.ffi_call`` with ``vmap_method="sequential"``) and differentiable
through ``jax.custom_vjp``. On CUDA the forward dispatches to the backend when
it serves the call; otherwise it runs plain jnp code. The backward is a
composite jnp backward that never materializes the full attention matrix. The ``scale``
argument is a static Python float. LSE outputs are non-differentiable.

fp32 precision: ``precision=`` (``allow_tf32=`` alias) wins; otherwise the
``PNO_ATTN_ROUTE`` override; otherwise ``"tf32"``.
``jax_default_matmul_precision`` does not change the default. The composite
backwards pass an explicit per-dot ``jax.lax.Precision`` (no global state).
"""

from __future__ import annotations

from functools import partial

import jax.numpy as jnp
import numpy as np
from jaxtyping import Float

import jax
from physicsnemo_ops._core.precision import (
    PRECISION_CODE,
    PrecisionName,
    backward_policy,
    no_tensor_kernel,
    resolve_precision,
)
from physicsnemo_ops._core.registry import OpDef
from physicsnemo_ops.ops.attention import (
    ATTN_APPLY,
    ATTN_LSE_REDUCE,
    ATTN_SDPA,
    backend_serves,
)

from .._dispatch import use_cuda_path as _on_cuda
from .._spec import dtype_code, jax_dtype, spec

# Elements per recompute buffer in the chunked backwards (~64 MB fp32).
_CHUNK_ELEMS = 1 << 24


def use_cuda_path(*arrays: jax.Array) -> bool:
    """
    Report whether a call goes to the backend's CUDA handlers.

    Parameters
    ----------
    *arrays : jax.Array
        The call's array operands; the first gives the dtype.

    Returns
    -------
    bool
        The operands are on CUDA with the backend in use, and it serves
        their dtype there.
    """
    return _on_cuda(*arrays) and backend_serves(dtype_code(arrays[0].dtype), True)


def _resolve(op: str, route_op: str, precision, allow_tf32) -> PrecisionName:
    """
    Resolve a call's fp32 precision (explicit > env override > ``"tf32"``).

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
        The explicit precision name.
    """
    return resolve_precision(op, route_op, precision, allow_tf32)


def _out_lse_types(opdef: OpDef, q: jax.Array) -> tuple[jax.ShapeDtypeStruct, jax.ShapeDtypeStruct]:
    """
    Describe the ``(out, lse)`` pair an op definition reports for queries ``q``.

    Parameters
    ----------
    opdef : OpDef
        The op's definition (``attn_sdpa`` or ``attn_lse_reduce``).
    q : jax.Array
        Queries ``(B, H, S, D)``.

    Returns
    -------
    tuple of jax.ShapeDtypeStruct
        Output types for ``jax.ffi.ffi_call``.
    """
    (out_shape, out_dtype), (lse_shape, lse_dtype) = opdef.abstract_eval(
        tuple(q.shape), dtype_code(q.dtype)
    )
    return (
        jax.ShapeDtypeStruct(out_shape, jax_dtype(out_dtype)),
        jax.ShapeDtypeStruct(lse_shape, jax_dtype(lse_dtype)),
    )


def _dot_precision(precision: str) -> jax.lax.Precision:
    """
    Per-dot ``jax.lax.Precision`` for a resolved precision name.

    Parameters
    ----------
    precision : str
        Resolved precision name.

    Returns
    -------
    jax.lax.Precision
        ``DEFAULT`` (TF32 on XLA:GPU) for ``"tf32"``, else ``HIGHEST``.
    """
    return jax.lax.Precision.DEFAULT if precision == "tf32" else jax.lax.Precision.HIGHEST


def _reference_bhnd(
    q: jax.Array, k: jax.Array, v: jax.Array, scale: float, precision: str = "tf32"
) -> tuple[jax.Array, jax.Array]:
    """
    Pure-jnp reference for (B, H, S|N, D) attention (fallback path).

    Parameters
    ----------
    q : jax.Array
        Queries ``(B, H, S, D)``.
    k : jax.Array
        Keys ``(B, H, N, D)``.
    v : jax.Array
        Values ``(B, H, N, D)``.
    scale : float
        Attention scale.
    precision : str, optional
        Resolved precision name.

    Returns
    -------
    tuple
        ``(out, lse)`` with fp32 softmax math and ``out`` in q's dtype.
    """
    acc = jnp.promote_types(q.dtype, jnp.float32)  # float64 stays float64
    dp = _dot_precision(precision)
    logits = jnp.einsum("bhsd,bhnd->bhsn", q.astype(acc), k.astype(acc), precision=dp) * scale
    lse = jax.nn.logsumexp(logits, axis=-1)
    w = jnp.exp(logits - lse[..., None])
    out = jnp.einsum("bhsn,bhnd->bhsd", w, v.astype(acc), precision=dp)
    return out.astype(q.dtype), lse


def _sdpa_ffi(
    q: jax.Array, k: jax.Array, v: jax.Array, scale: float, precision: str = "tf32"
) -> tuple[jax.Array, jax.Array]:
    """
    Invoke the compiled ``pno_attn_sdpa_fwd`` XLA FFI handler.

    Parameters
    ----------
    q : jax.Array
        Queries ``(B, H, Nq, D)``.
    k : jax.Array
        Keys ``(B, H, Nkv, D)``.
    v : jax.Array
        Values ``(B, H, Nkv, D)``.
    scale : float
        Attention scale (static).
    precision : str, optional
        Resolved precision name (static).

    Returns
    -------
    tuple
        ``(out, lse)``.
    """
    out_t, lse_t = _out_lse_types(ATTN_SDPA, q)
    out, lse = jax.ffi.ffi_call("pno_attn_sdpa_fwd", (out_t, lse_t), vmap_method="sequential")(
        q, k, v, scale=np.float32(scale), precision=np.int64(PRECISION_CODE[precision])
    )
    return out, lse


def _lse_reduce_ffi(
    q: jax.Array, k: jax.Array, v: jax.Array, scale: float, precision: str = "tf32"
) -> tuple[jax.Array, jax.Array]:
    """
    Invoke the compiled ``pno_attn_lse_reduce_fwd`` XLA FFI handler.

    Parameters
    ----------
    q : jax.Array
        Queries ``(B, H, S, D)``.
    k : jax.Array
        Keys ``(B, H, N, D)``.
    v : jax.Array
        Values ``(B, H, N, D)``.
    scale : float
        Attention scale (static).
    precision : str, optional
        Resolved precision name (static).

    Returns
    -------
    tuple
        ``(out, lse)``.
    """
    from physicsnemo_ops import _C

    batch, heads, n_q, dim_head = q.shape
    ws_bytes = int(_C.attn_lse_reduce_workspace_size(batch, k.shape[2], heads, n_q, dim_head, -1))
    out_t, lse_t = _out_lse_types(ATTN_LSE_REDUCE, q)
    ws_t = jax.ShapeDtypeStruct((max(ws_bytes, 1),), jnp.uint8)
    out, lse, _ = jax.ffi.ffi_call(
        "pno_attn_lse_reduce_fwd", (out_t, lse_t, ws_t), vmap_method="sequential"
    )(q, k, v, scale=np.float32(scale), precision=np.int64(PRECISION_CODE[precision]))
    return out, lse


def _apply_ffi(
    kq: jax.Array, keys: jax.Array, values: jax.Array, scale: float, precision: str = "tf32"
) -> jax.Array:
    """
    Invoke the compiled ``pno_attn_apply_fwd`` XLA FFI handler.

    Parameters
    ----------
    kq : jax.Array
        Token-major queries ``(B, N, H, D)``.
    keys : jax.Array
        Keys ``(B, H, S, D)``.
    values : jax.Array
        Values ``(B, H, S, D)``.
    scale : float
        Attention scale (static).
    precision : str, optional
        Resolved precision name (static).

    Returns
    -------
    jax.Array
        ``out (B, N, H, D)``.
    """
    from physicsnemo_ops import _C

    batch, n, heads, _ = kq.shape
    ws_bytes = int(_C.attn_apply_workspace_size(batch, n, heads))
    out_shape, out_dtype = ATTN_APPLY.abstract_eval(tuple(kq.shape), dtype_code(kq.dtype))
    out_t = jax.ShapeDtypeStruct(out_shape, jax_dtype(out_dtype))
    ws_t = jax.ShapeDtypeStruct((max(ws_bytes, 1),), jnp.uint8)
    out, _ = jax.ffi.ffi_call("pno_attn_apply_fwd", (out_t, ws_t), vmap_method="sequential")(
        kq, keys, values, scale=np.float32(scale), precision=np.int64(PRECISION_CODE[precision])
    )
    return out


def _bhnd_chunked_vjp(q, k, v, out, lse, scale, grad_out, precision="tf32"):
    """
    Flash-style chunked backward for (B, H, *, D) attention (jnp).

    Parameters
    ----------
    q : jax.Array
        Queries ``(B, H, Nq, D)``.
    k : jax.Array
        Keys ``(B, H, Nkv, D)``.
    v : jax.Array
        Values ``(B, H, Nkv, D)``.
    out : jax.Array
        Forward output.
    lse : jax.Array
        Forward log-sum-exp ``(B, H, Nq)``.
    scale : float
        Attention scale.
    grad_out : jax.Array
        Cotangent of ``out``.
    precision : str, optional
        Resolved precision (per-dot ``jax.lax.Precision``).

    Returns
    -------
    tuple
        ``(dq, dk, dv)`` in the input dtypes.
    """
    acc = jnp.promote_types(q.dtype, jnp.float32)  # float64 stays float64
    dp = _dot_precision(precision)
    batch, heads, n_q, _ = q.shape
    n_kv = k.shape[2]
    qf = q.astype(acc)
    gof = grad_out.astype(acc)
    d_row = (gof * out.astype(acc)).sum(-1)
    dq = jnp.zeros_like(qf)
    dk_parts = []
    dv_parts = []
    chunk = max(128, min(max(n_kv, 1), _CHUNK_ELEMS // max(1, batch * heads * n_q)))
    for j0 in range(0, n_kv, chunk):
        j1 = min(n_kv, j0 + chunk)
        k_c = k[:, :, j0:j1].astype(acc)
        v_c = v[:, :, j0:j1].astype(acc)
        s_c = jnp.einsum("bhqd,bhnd->bhqn", qf, k_c, precision=dp) * scale
        p_c = jnp.exp(s_c - lse[..., None])
        dv_parts.append(jnp.einsum("bhqn,bhqd->bhnd", p_c, gof, precision=dp).astype(v.dtype))
        dpv = jnp.einsum("bhqd,bhnd->bhqn", gof, v_c, precision=dp)
        ds = p_c * (dpv - d_row[..., None]) * scale
        dq = dq + jnp.einsum("bhqn,bhnd->bhqd", ds, k_c, precision=dp)
        dk_parts.append(jnp.einsum("bhqn,bhqd->bhnd", ds, qf, precision=dp).astype(k.dtype))
    if dk_parts:
        dk = jnp.concatenate(dk_parts, axis=2)
        dv = jnp.concatenate(dv_parts, axis=2)
    else:
        dk = jnp.zeros_like(k)
        dv = jnp.zeros_like(v)
    return dq.astype(q.dtype), dk, dv


def _make_bhnd(name: str, ffi_fn):
    """
    Build the custom_vjp-wrapped forward for a (B, H, S|N, D) op.

    Parameters
    ----------
    name : str
        Op name (``attn_sdpa`` or ``attn_lse_reduce``).
    ffi_fn : callable
        The FFI forward returning ``(out, lse)``.

    Returns
    -------
    callable
        ``f(q, k, v, scale, precision) -> (out, lse)`` with a custom VJP.
    """
    bwd_op = {"attn_sdpa": "sdpa_bwd", "attn_lse_reduce": "lse_reduce_bwd"}[name]

    @partial(jax.custom_vjp, nondiff_argnums=(3, 4))
    def _f(q, k, v, scale, precision):
        """
        Run the forward (FFI on CUDA, jnp reference elsewhere).

        Parameters
        ----------
        q : jax.Array
            Queries ``(B, H, S, D)``.
        k : jax.Array
            Keys ``(B, H, N, D)``.
        v : jax.Array
            Values ``(B, H, N, D)``.
        scale : float
            Attention scale (static; nondiff argnum).
        precision : str
            Resolved precision name (static; nondiff argnum).

        Returns
        -------
        tuple
            ``(out, lse)``.
        """
        if use_cuda_path(q, k, v):
            return ffi_fn(q, k, v, scale, precision)
        return _reference_bhnd(q, k, v, scale, precision)

    def _fwd(q, k, v, scale, precision):
        """
        Run the VJP forward rule.

        Parameters
        ----------
        q : jax.Array
            Queries.
        k : jax.Array
            Keys.
        v : jax.Array
            Values.
        scale : float
            Attention scale (static).
        precision : str
            Resolved precision name (static).

        Returns
        -------
        tuple
            ``((out, lse), residuals)``.
        """
        out, lse = _f(q, k, v, scale, precision)
        return (out, lse), (q, k, v, out, lse)

    def _bwd(scale, precision, res, cotangents):
        """
        Run the VJP backward rule (chunked composite recompute).

        Parameters
        ----------
        scale : float
            Attention scale (static).
        precision : str
            Resolved precision name (static).
        res : tuple
            Residuals ``(q, k, v, out, lse)``.
        cotangents : tuple
            ``(grad_out, grad_lse)``; the LSE output is non-differentiable.

        Returns
        -------
        tuple
            ``(dq, dk, dv)``.
        """
        q, k, v, out, lse = res
        grad_out, _ = cotangents
        cuda = use_cuda_path(q, k, v)
        precision, strict = backward_policy(bwd_op, q.dtype == jnp.float32, precision, cuda)
        if strict:
            raise no_tensor_kernel(bwd_op)
        return _bhnd_chunked_vjp(q, k, v, out, lse, scale, grad_out, precision)

    _f.defvjp(_fwd, _bwd)
    return _f


_attn_sdpa = _make_bhnd("attn_sdpa", _sdpa_ffi)
_attn_lse_reduce = _make_bhnd("attn_lse_reduce", _lse_reduce_ffi)


@partial(jax.custom_vjp, nondiff_argnums=(3, 4))
def _attn_apply(kq, keys, values, scale, precision):
    """
    Compute attn_apply through the FFI handler, under a custom VJP.

    Parameters
    ----------
    kq : jax.Array
        Token-major queries ``(B, N, H, D)``.
    keys : jax.Array
        Keys ``(B, H, S, D)``.
    values : jax.Array
        Values ``(B, H, S, D)``.
    scale : float
        Attention scale (static; nondiff argnum).
    precision : str
        Resolved precision name (static; nondiff argnum).

    Returns
    -------
    jax.Array
        ``out (B, N, H, D)``.
    """
    acc = jnp.promote_types(kq.dtype, jnp.float32)  # float64 stays float64
    if use_cuda_path(kq, keys, values):
        return _apply_ffi(kq, keys, values, scale, precision)
    dp = _dot_precision(precision)
    logits = jnp.einsum("bnhd,bhsd->bnhs", kq.astype(acc), keys.astype(acc), precision=dp) * scale
    w = jax.nn.softmax(logits, axis=-1)
    out = jnp.einsum("bnhs,bhsd->bnhd", w, values.astype(acc), precision=dp)
    return out.astype(kq.dtype)


def _apply_fwd(kq, keys, values, scale, precision):
    """
    Forward rule for the attn_apply VJP.

    Parameters
    ----------
    kq : jax.Array
        Token-major queries.
    keys : jax.Array
        Keys.
    values : jax.Array
        Values.
    scale : float
        Attention scale (static).
    precision : str
        Resolved precision name (static).

    Returns
    -------
    tuple
        ``(out, residuals)``; probabilities are recomputed in the backward.
    """
    return _attn_apply(kq, keys, values, scale, precision), (kq, keys, values)


def _apply_bwd(scale, precision, res, grad_out):
    """
    Chunked-recompute backward for attn_apply (jnp).

    Parameters
    ----------
    scale : float
        Attention scale (static).
    precision : str
        Resolved precision name (static; per-dot ``jax.lax.Precision``).
    res : tuple
        Residuals ``(kq, keys, values)``.
    grad_out : jax.Array
        Cotangent of ``out``.

    Returns
    -------
    tuple
        ``(dkq, dkeys, dvalues)``.
    """
    kq, keys, values = res
    acc = jnp.promote_types(kq.dtype, jnp.float32)  # float64 stays float64
    precision, strict = backward_policy(
        "apply_bwd", kq.dtype == jnp.float32, precision, use_cuda_path(kq, keys, values)
    )
    if strict:  # route tensor rules out the composite backward below
        raise no_tensor_kernel("apply_bwd")
    dp = _dot_precision(precision)
    batch, n, heads, _ = kq.shape
    n_keys = keys.shape[2]
    keys_f = keys.astype(acc)
    vf = values.astype(acc)
    dk = jnp.zeros_like(keys_f)
    dv = jnp.zeros_like(vf)
    dkq_parts = []
    chunk = max(1024, min(max(n, 1), _CHUNK_ELEMS // max(1, batch * heads * n_keys)))
    for t0 in range(0, n, chunk):
        t1 = min(n, t0 + chunk)
        kq_c = kq[:, t0:t1].astype(acc)
        go_c = grad_out[:, t0:t1].astype(acc)
        s_c = jnp.einsum("bnhd,bhsd->bnhs", kq_c, keys_f, precision=dp) * scale
        p_c = jax.nn.softmax(s_c, axis=-1)
        dv = dv + jnp.einsum("bnhs,bnhd->bhsd", p_c, go_c, precision=dp)
        dpv = jnp.einsum("bnhd,bhsd->bnhs", go_c, vf, precision=dp)
        ds = p_c * (dpv - (dpv * p_c).sum(-1, keepdims=True)) * scale
        dkq_parts.append(jnp.einsum("bnhs,bhsd->bnhd", ds, keys_f, precision=dp).astype(kq.dtype))
        dk = dk + jnp.einsum("bnhs,bnhd->bhsd", ds, kq_c, precision=dp)
    dkq = jnp.concatenate(dkq_parts, axis=1) if dkq_parts else jnp.zeros_like(kq)
    return dkq, dk.astype(keys.dtype), dv.astype(values.dtype)


_attn_apply.defvjp(_apply_fwd, _apply_bwd)


def attn_sdpa(
    q: Float[jax.Array, "batch heads n_q dim"],
    k: Float[jax.Array, "batch heads n_kv dim"],
    v: Float[jax.Array, "batch heads n_kv dim"],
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
    q : Float[jax.Array, "batch heads n_q dim"]
        Queries.
    k : Float[jax.Array, "batch heads n_kv dim"]
        Keys.
    v : Float[jax.Array, "batch heads n_kv dim"]
        Values.
    scale : float or None, optional
        Attention scale; defaults to ``1 / sqrt(dim)``.
    return_lse : bool, optional
        Also return the fp32 log-sum-exp ``(batch, heads, n_q)``
        (non-differentiable).
    precision : {"ieee", "tf32x3", "tf32"} or None, optional
        fp32 precision class (forward and backward). None follows the
        ``PNO_ATTN_ROUTE`` override, else ``"tf32"``
        (``jax_default_matmul_precision`` is ignored).
        ``"tf32x3"`` runs the exact path. 16-bit is unaffected.
    allow_tf32 : bool or None, optional
        Alias: True -> ``"tf32"``, False -> ``"ieee"``; conflicting with
        ``precision`` raises ValueError.

    Returns
    -------
    jax.Array or tuple
        ``out``, or ``(out, lse)`` when ``return_lse``.

    Notes
    -----
    jit- and vmap-compatible; reverse mode is a composite jnp backward.
    Non-CUDA backends fall back to a pure-jnp reference.
    """
    if scale is None:
        scale = float(q.shape[-1]) ** -0.5
    scale = float(scale)
    prec = _resolve("attn_sdpa", "sdpa", precision, allow_tf32)
    ATTN_SDPA.validate(spec(q), spec(k), spec(v), scale)
    out, lse = _attn_sdpa(q, k, v, scale, prec)
    return (out, jax.lax.stop_gradient(lse)) if return_lse else out


def attn_lse_reduce(
    q: Float[jax.Array, "batch heads n_q dim"],
    k: Float[jax.Array, "batch heads n_kv dim"],
    v: Float[jax.Array, "batch heads n_kv dim"],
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
    q : Float[jax.Array, "batch heads n_q dim"]
        Queries.
    k : Float[jax.Array, "batch heads n_kv dim"]
        Keys.
    v : Float[jax.Array, "batch heads n_kv dim"]
        Values.
    scale : float or None, optional
        Attention scale; defaults to ``1 / sqrt(dim)``.
    return_lse : bool, optional
        Also return the fp32 log-sum-exp (non-differentiable).
    precision : {"ieee", "tf32x3", "tf32"} or None, optional
        fp32 precision class (forward and backward). None follows the
        ``PNO_ATTN_ROUTE`` override, else ``"tf32"``
        (``jax_default_matmul_precision`` is ignored).
        ``"tf32x3"`` runs the exact path. 16-bit is unaffected.
    allow_tf32 : bool or None, optional
        Alias: True -> ``"tf32"``, False -> ``"ieee"``; conflicting with
        ``precision`` raises ValueError.

    Returns
    -------
    jax.Array or tuple
        ``out``, or ``(out, lse)`` when ``return_lse``.
    """
    if scale is None:
        scale = float(q.shape[-1]) ** -0.5
    scale = float(scale)
    prec = _resolve("attn_lse_reduce", "lse_reduce", precision, allow_tf32)
    ATTN_LSE_REDUCE.validate(spec(q), spec(k), spec(v), scale)
    out, lse = _attn_lse_reduce(q, k, v, scale, prec)
    return (out, jax.lax.stop_gradient(lse)) if return_lse else out


def attn_apply(
    kq: Float[jax.Array, "batch n_tokens heads dim"],
    keys: Float[jax.Array, "batch heads n_keys dim"],
    values: Float[jax.Array, "batch heads n_keys dim"],
    *,
    scale: float | None = None,
    precision: PrecisionName | None = None,
    allow_tf32: bool | None = None,
    key_bias: Float[jax.Array, "batch heads n_keys"] | None = None,
) -> Float[jax.Array, "batch n_tokens heads dim"]:
    """
    Attention of every token over a small set of keys.

    ``out[b, n, h] = softmax_s(kq[b, n, h] . keys[b, h, s] * scale +
    key_bias[b, h, s]) @ values[b, h, s]``. The queries are token-major,
    ``(B, N, H, D)``; the keys and values are a small set per head. Use it to
    hand a few tokens back to many: the second step of FLARE and, with
    ``key_bias``, the slice decode of physics attention.

    Parameters
    ----------
    kq : Float[jax.Array, "batch n_tokens heads dim"]
        Token-major queries.
    keys : Float[jax.Array, "batch heads n_keys dim"]
        Keys.
    values : Float[jax.Array, "batch heads n_keys dim"]
        Values.
    scale : float or None, optional
        Attention scale; defaults to ``1 / sqrt(dim)``.
    precision : {"ieee", "tf32x3", "tf32"} or None, optional
        fp32 precision class (forward and backward). None follows the
        ``PNO_ATTN_ROUTE`` override, else ``"tf32"``
        (``jax_default_matmul_precision`` is ignored).
        ``"tf32x3"`` runs the exact path. 16-bit is unaffected.
    allow_tf32 : bool or None, optional
        Alias: True -> ``"tf32"``, False -> ``"ieee"``; conflicting with
        ``precision`` raises ValueError.
    key_bias : Float[jax.Array, "batch heads n_keys"] or None, optional
        Additive logit bias per key, ``(B or 1, H, S)``:
        ``softmax_s(kq . keys * scale + key_bias)``. Differentiable. A call
        with a bias runs ``jax.numpy`` math.

    Returns
    -------
    Float[jax.Array, "batch n_tokens heads dim"]
        Attention output in the input dtype.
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
        # Plain jnp math, differentiated by JAX.
        dp = _dot_precision(prec)
        acc = jnp.float64 if kq.dtype == jnp.float64 else jnp.float32
        logits = jnp.einsum("bnhd,bhsd->bnhs", kq.astype(acc), keys.astype(acc), precision=dp)
        w = jax.nn.softmax(logits * scale + key_bias.astype(acc)[:, None], axis=-1)
        biased = jnp.einsum("bnhs,bhsd->bnhd", w, values.astype(acc), precision=dp)
        return biased.astype(kq.dtype)
    out: jax.Array = _attn_apply(kq, keys, values, scale, prec)
    return out


# Re-exported last: the FLARE module imports the ops defined above. The
# ``flare_attention`` submodule stays importable by its full dotted path.
from .flare_attention import flare_attention

__all__ = ["attn_apply", "attn_lse_reduce", "attn_sdpa", "flare_attention"]
