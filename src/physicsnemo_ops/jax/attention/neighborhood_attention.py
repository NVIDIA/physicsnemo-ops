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
JAX frontend for 2D neighborhood attention (``attn_na2d``).

On CUDA with the backend installed, the forward and backward run on the
backend through XLA FFI (``pno_attn_na2d_fwd`` / ``pno_attn_na2d_bwd``;
jit-compatible, ``vmap_method="sequential"``, bitwise deterministic) for the
calls it reports it serves (by dtype, head dim and precision). Every other
call runs jnp math chunked over query rows, whose VJP is JAX's own (so
higher-order derivatives are exact); in deterministic mode
(``physicsnemo_ops.use_deterministic_algorithms(True)``, read when the call is
traced) it gathers window rows with an exact one-hot product, so its
gradient sums overlapping windows in a fixed order. The window, scale and
precision are static.
"""

from __future__ import annotations

from functools import partial

import jax.numpy as jnp
import numpy as np
from jaxtyping import Float

import jax
from physicsnemo_ops import _backend
from physicsnemo_ops._core.determinism import are_deterministic_algorithms_enabled
from physicsnemo_ops._core.dtypes import DType
from physicsnemo_ops._core.precision import PRECISION_CODE, PrecisionName, _explicit_precision
from physicsnemo_ops.ops.neighborhood_attention import ATTN_NA2D

from .._dispatch import use_cuda_path
from .._spec import dtype_code, spec
from . import _CHUNK_ELEMS, _dot_precision


def _windows(n: int, k: int) -> jax.Array:
    """
    Return the first key index of every query's window along one axis.

    Parameters
    ----------
    n : int
        Axis length.
    k : int
        Odd window size, ``<= n``.

    Returns
    -------
    jax.Array
        ``(n,)`` int32 ``clip(i - k // 2, 0, n - k)``.
    """
    return jnp.clip(jnp.arange(n) - k // 2, 0, n - k)


def _native(q, k, v, kernel_h, kernel_w, scale, precision):
    """
    Compute attn_na2d as jnp math, chunked over query rows.

    Each query row attends to the ``kernel_h`` key rows of its window over
    the full width, with the logits outside its window columns masked to
    -inf; GEMMs and the softmax run in ``promote(dtype, float32)``.

    Parameters
    ----------
    q, k, v : jax.Array
        ``(B, H, W, heads, D)``.
    kernel_h, kernel_w : int
        Odd window sizes.
    scale : float
        Attention scale.
    precision : str
        Resolved precision name (per-dot ``jax.lax.Precision``).

    Returns
    -------
    tuple of jax.Array
        ``out`` ``(B, H, W, heads, D)`` in the input dtype and the
        natural-log float32 ``lse`` ``(B, heads, H, W)``.
    """
    batch, height, width, heads, _ = q.shape
    acc = jnp.promote_types(q.dtype, jnp.float32)
    dot = _dot_precision(precision)
    rows = _windows(height, kernel_h)
    cols = _windows(width, kernel_w)
    key_cols = jnp.arange(width)
    outside = ((key_cols < cols[:, None]) | (key_cols >= cols[:, None] + kernel_w))[:, None, :]
    step = max(1, _CHUNK_ELEMS // max(batch * heads * width * kernel_h * width, 1))
    take = _take_rows_fixed_order if are_deterministic_algorithms_enabled() else _take_rows
    outs, lses = [], []
    for y0 in range(0, height, step):
        y1 = min(height, y0 + step)
        idx = rows[y0:y1, None] + jnp.arange(kernel_h)
        k_rows = take(k, idx, acc)
        v_rows = take(v, idx, acc)
        logits = (
            jnp.einsum("bnxhd,bnizhd->bnhxiz", q[:, y0:y1].astype(acc), k_rows, precision=dot)
            * scale
        )
        logits = jnp.where(outside, -jnp.inf, logits).reshape(*logits.shape[:4], -1)
        lse = jax.nn.logsumexp(logits, axis=-1)
        p = jnp.exp(logits - lse[..., None]).reshape(*logits.shape[:4], kernel_h, width)
        outs.append(jnp.einsum("bnhxiz,bnizhd->bnxhd", p, v_rows, precision=dot).astype(q.dtype))
        lses.append(lse)
    out = jnp.concatenate(outs, axis=1)
    lse = jnp.concatenate(lses, axis=1).transpose(0, 2, 1, 3).astype(jnp.float32)
    return out, lse


def _take_rows(t: jax.Array, idx: jax.Array, acc) -> jax.Array:
    """
    Gather window rows: ``t[:, idx]`` in ``acc``.

    Parameters
    ----------
    t : jax.Array
        ``(B, H, W, heads, D)``.
    idx : jax.Array
        ``(n, kernel_h)`` row indices.
    acc : dtype
        Accumulation dtype.

    Returns
    -------
    jax.Array
        ``(B, n, kernel_h, W, heads, D)``. Its gradient is a scatter-add
        over repeated rows (not bitwise reproducible on GPU).
    """
    return t[:, idx].astype(acc)


def _take_rows_fixed_order(t: jax.Array, idx: jax.Array, acc) -> jax.Array:
    """
    Gather window rows as an exact one-hot product (deterministic mode).

    Parameters
    ----------
    t : jax.Array
        ``(B, H, W, heads, D)``.
    idx : jax.Array
        ``(n, kernel_h)`` row indices.
    acc : dtype
        Accumulation dtype (float32 or float64).

    Returns
    -------
    jax.Array
        ``t[:, idx]`` in ``acc``. The product picks one row per output at
        ``HIGHEST`` precision, so it is exact, and its gradient is a dot that
        sums repeated rows in a fixed order.
    """
    onehot = (idx[..., None] == jnp.arange(t.shape[1])).astype(acc)
    return jnp.einsum(
        "nir,brwhd->bniwhd", onehot, t.astype(acc), precision=jax.lax.Precision.HIGHEST
    )


def _backend_serves(q, k, v, precision) -> bool:
    """
    Ask the backend whether its CUDA path serves a call.

    Parameters
    ----------
    q, k, v : jax.Array
        Validated operands.
    precision : str
        Resolved precision name.

    Returns
    -------
    bool
        The CUDA path is in use and the backend serves the dtype, head dim
        and precision.
    """
    code = dtype_code(q.dtype)
    if not isinstance(code, DType) or not use_cuda_path(q, k, v):
        return False
    serves = getattr(_backend.module(), "attn_na2d_serves", None)
    return serves is not None and bool(
        serves(int(code), int(q.shape[-1]), PRECISION_CODE[precision], True)
    )


def _fwd_ffi(q, k, v, kernel_h, kernel_w, scale, precision):
    """
    Invoke the compiled ``pno_attn_na2d_fwd`` XLA FFI handler.

    Parameters
    ----------
    q, k, v : jax.Array
        ``(B, H, W, heads, D)``.
    kernel_h, kernel_w : int
        Odd window sizes (static).
    scale : float
        Attention scale (static).
    precision : str
        Resolved precision name (static).

    Returns
    -------
    tuple of jax.Array
        ``(out, lse)``.
    """
    batch, height, width, heads, _ = q.shape
    out_t = jax.ShapeDtypeStruct(q.shape, q.dtype)
    lse_t = jax.ShapeDtypeStruct((batch, heads, height, width), jnp.float32)
    return jax.ffi.ffi_call("pno_attn_na2d_fwd", (out_t, lse_t), vmap_method="sequential")(
        q,
        k,
        v,
        kernel_h=np.int64(kernel_h),
        kernel_w=np.int64(kernel_w),
        scale=np.float32(scale),
        precision=np.int64(PRECISION_CODE[precision]),
    )


def _bwd_ffi(q, k, v, out, lse, grad_out, kernel_h, kernel_w, scale, precision):
    """
    Invoke the compiled ``pno_attn_na2d_bwd`` XLA FFI handler.

    Parameters
    ----------
    q, k, v : jax.Array
        Forward inputs.
    out, lse : jax.Array
        Forward outputs.
    grad_out : jax.Array
        Cotangent of ``out``.
    kernel_h, kernel_w : int
        Odd window sizes (static).
    scale : float
        Attention scale (static).
    precision : str
        Resolved precision name (static).

    Returns
    -------
    tuple of jax.Array
        ``(dq, dk, dv)``; the handler's ``delta`` scratch is dropped.
    """
    grad_t = jax.ShapeDtypeStruct(q.shape, q.dtype)
    delta_t = jax.ShapeDtypeStruct(lse.shape, jnp.float32)
    dq, dk, dv, _ = jax.ffi.ffi_call(
        "pno_attn_na2d_bwd", (grad_t, grad_t, grad_t, delta_t), vmap_method="sequential"
    )(
        q,
        k,
        v,
        out,
        grad_out.astype(q.dtype),
        lse,
        kernel_h=np.int64(kernel_h),
        kernel_w=np.int64(kernel_w),
        scale=np.float32(scale),
        precision=np.int64(PRECISION_CODE[precision]),
    )
    return dq, dk, dv


@partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6))
def _attn_na2d(q, k, v, kernel_h, kernel_w, scale, precision):
    """
    Run the forward (the backend through FFI when it serves the call, else jnp math).

    Parameters
    ----------
    q, k, v : jax.Array
        ``(B, H, W, heads, D)``.
    kernel_h, kernel_w : int
        Odd window sizes (static).
    scale : float
        Attention scale (static).
    precision : str
        Resolved precision name (static).

    Returns
    -------
    tuple of jax.Array
        ``(out, lse)``.
    """
    if _backend_serves(q, k, v, precision):
        return _fwd_ffi(q, k, v, kernel_h, kernel_w, scale, precision)
    return _native(q, k, v, kernel_h, kernel_w, scale, precision)


def _vjp_fwd(q, k, v, kernel_h, kernel_w, scale, precision):
    """
    Run the VJP forward rule.

    Parameters
    ----------
    q, k, v : jax.Array
        ``(B, H, W, heads, D)``.
    kernel_h, kernel_w : int
        Odd window sizes (static).
    scale : float
        Attention scale (static).
    precision : str
        Resolved precision name (static).

    Returns
    -------
    tuple
        ``((out, lse), residuals)``.
    """
    out, lse = _attn_na2d(q, k, v, kernel_h, kernel_w, scale, precision)
    return (out, lse), (q, k, v, out, lse)


def _vjp_bwd(kernel_h, kernel_w, scale, precision, res, cotangents):
    """
    Run the VJP backward rule.

    Parameters
    ----------
    kernel_h, kernel_w : int
        Odd window sizes (static).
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
    if _backend_serves(q, k, v, precision):
        return _bwd_ffi(q, k, v, out, lse, grad_out, kernel_h, kernel_w, scale, precision)
    _, vjp = jax.vjp(
        lambda q_, k_, v_: _native(q_, k_, v_, kernel_h, kernel_w, scale, precision)[0], q, k, v
    )
    return vjp(grad_out)


_attn_na2d.defvjp(_vjp_fwd, _vjp_bwd)


def attn_na2d(
    q: Float[jax.Array, "batch height width heads dim_head"],
    k: Float[jax.Array, "batch height width heads dim_head"],
    v: Float[jax.Array, "batch height width heads dim_head"],
    kernel_size: int | tuple[int, int],
    *,
    scale: float | None = None,
    precision: PrecisionName | None = None,
    return_lse: bool = False,
):
    """
    2D neighborhood attention with NATTEN's window semantics.

    Parameters
    ----------
    q : Float[jax.Array, "batch height width heads dim_head"]
        Queries.
    k : Float[jax.Array, "batch height width heads dim_head"]
        Keys, same shape and dtype.
    v : Float[jax.Array, "batch height width heads dim_head"]
        Values, same shape and dtype.
    kernel_size : int or tuple of int
        Odd window size, or ``(kernel_h, kernel_w)``; at most ``(H, W)``.
    scale : float, optional
        Attention scale; defaults to ``dim_head ** -0.5``.
    precision : {"tf32", "tf32x3", "ieee"} or None, optional
        float32 GEMM class; defaults to ``"tf32"``: ``"tf32"`` rounds GEMM
        operands to TF32, ``"tf32x3"`` is split-TF32 (fp32-class) and
        ``"ieee"`` is full fp32 (jnp math at ``HIGHEST`` precision).
    return_lse : bool, optional
        Also return the natural-log float32 log-sum-exp
        ``(batch, heads, height, width)`` (non-differentiable).

    Returns
    -------
    jax.Array or tuple
        ``out``, or ``(out, lse)`` when ``return_lse``.

    Raises
    ------
    TypeError
        For mixed or non-floating dtypes.
    ValueError
        For mismatched shapes, an even window, one larger than the grid, or
        a non-finite scale.

    Notes
    -----
    jit-, grad- and vmap-compatible; see the module docstring for when the
    backend runs the call (bitwise deterministic forward and backward).
    """
    kh, kw = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
    kh, kw = int(kh), int(kw)
    if scale is None:
        scale = float(q.shape[-1]) ** -0.5
    ATTN_NA2D.validate(spec(q), spec(k), spec(v), kh, kw, scale)
    prec: PrecisionName = _explicit_precision("attn_na2d", precision, None) or "tf32"
    out, lse = _attn_na2d(q, k, v, kh, kw, float(scale), prec)
    return (out, jax.lax.stop_gradient(lse)) if return_lse else out
