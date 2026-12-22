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
FLARE and FLARE++ attention from the public ops.

Attention through a few learned queries.

A reference implementation to copy into a model. It has no parameters: the
model owns the learned queries and whatever produces the keys and values of
its points. FLARE (Puri et al., arXiv 2508.12594) does two steps, one op each:

1. Pool (``attn_lse_reduce``): the ``S`` queries attend over all the points,
   which gives ``S`` pooled tokens per head.
2. Read back (``attn_apply``): every point attends over the ``S`` queries and
   reads the pooled tokens.

FLARE++ (Puri et al., arXiv 2608.11519) first builds the queries from the
input: learned seeds pool the synthesis keys of the points (which are also
their values), and the result is added, through a learned per-head gate, to the
normalized fixed queries. The pool and read-back steps then run with these
queries. The cost is linear in the number of points in both cases.
"""

from __future__ import annotations

from typing import Literal

from jaxtyping import Float

import torch
from physicsnemo_ops._core.precision import PrecisionName
from physicsnemo_ops.torch.layer_norm import layer_norm, rms_norm

from . import (
    _apply_route_backward,
    _composite_vjp,
    _lse_reduce_bwd_accum_dk,
    _lse_reduce_bwd_sum_kv,
    _resolve,
    _use_dispatcher,
    attn_apply,
    attn_apply_impls,
    attn_lse_reduce,
    attn_lse_reduce_impls,
)

NormName = Literal["rms", "layer"]
_DEFAULT_EPS = {"rms": 1e-6, "layer": 1e-5}


def flare_attention(
    queries: Float[torch.Tensor, "batch_or_1 heads n_queries dim_head"],
    keys: Float[torch.Tensor, "batch n_points heads dim_head"],
    values: Float[torch.Tensor, "batch n_points heads dim_head"],
    *,
    scale: float | None = None,
    precision: PrecisionName | None = None,
    seeds: Float[torch.Tensor, "batch_or_1 heads n_queries dim_head"] | None = None,
    synth_keys: Float[torch.Tensor, "batch n_points heads dim_head"] | None = None,
    gate_logit: Float[torch.Tensor, " heads"] | None = None,
    norm: NormName | None = None,
    key_norm_weight: Float[torch.Tensor, " dim_head"] | None = None,
    key_norm_bias: Float[torch.Tensor, " dim_head"] | None = None,
    seed_norm_weight: Float[torch.Tensor, " dim_head"] | None = None,
    seed_norm_bias: Float[torch.Tensor, " dim_head"] | None = None,
    norm_eps: float | None = None,
) -> Float[torch.Tensor, "batch n_points heads dim_head"]:
    """
    Pool the points into the queries, then let every point read them back.

    Without ``seeds``, ``synth_keys`` and ``gate_logit`` this is FLARE; with all
    three it is FLARE++, whose queries are synthesized from the input.

    Parameters
    ----------
    queries : Float[torch.Tensor, "batch_or_1 heads n_queries dim_head"]
        Learned queries (FLARE++: the fixed anchor queries); a leading 1 is
        shared by the batch.
    keys : Float[torch.Tensor, "batch n_points heads dim_head"]
        Keys of the points.
    values : Float[torch.Tensor, "batch n_points heads dim_head"]
        Values of the points.
    scale : float or None, optional
        Attention scale of every step; None is ``1 / sqrt(dim_head)``.
    precision : {"ieee", "tf32x3", "tf32"} or None, optional
        Float32 matmul precision of the ops; None takes their default.
    seeds : Float[torch.Tensor, "batch_or_1 heads n_queries dim_head"] or None, optional
        FLARE++ learned seeds that pool the synthesis keys.
    synth_keys : Float[torch.Tensor, "batch n_points heads dim_head"] or None, optional
        FLARE++ synthesis keys of the points, also used as the synthesis values.
    gate_logit : Float[torch.Tensor, " heads"] or None, optional
        FLARE++ per-head gate logit; the synthesized queries are scaled by
        ``sigmoid(gate_logit)``.
    norm : {"rms", "layer"} or None, optional
        Per-head normalization over ``dim_head`` of the keys, the queries and
        (FLARE++) the seeds and synthesis keys. None normalizes nothing.
    key_norm_weight, key_norm_bias : Float[torch.Tensor, " dim_head"] or None, optional
        Learned scale (and, for ``norm="layer"``, shift) of the key norm.
        None is no scale (no shift).
    seed_norm_weight, seed_norm_bias : Float[torch.Tensor, " dim_head"] or None, optional
        The same for the seed norm.
    norm_eps : float or None, optional
        Epsilon of every norm; None is 1e-6 for ``"rms"`` and 1e-5 for
        ``"layer"``.

    Returns
    -------
    Float[torch.Tensor, "batch n_points heads dim_head"]
        Attended point features.

    Notes
    -----
    With ``norm`` set, FLARE++ computes (per head, ``Na`` a norm with its
    learned parameters and ``N0`` one without)::

        Qd = SDPA(Na(seeds), N0(synth_keys), N0(synth_keys))
        Q  = N0(queries) + sigmoid(gate_logit) * Qd        # in float32
        Z  = SDPA(Q, Na(keys), values)
        Y  = SDPA(Na(keys), Q, Z)

    FLARE with ``norm`` set uses ``N0(queries)`` and ``Na(keys)`` the same way.
    The query terms (the queries' and seeds' norms and the gated sum) are formed
    in float32 (or the wider dtype of ``keys``) and cast to the dtype of
    ``keys``; ``Qd`` itself comes out of the attention in the dtype of ``keys``.
    """
    _check(
        queries,
        keys,
        values,
        seeds,
        synth_keys,
        gate_logit,
        norm,
        key_norm_weight,
        key_norm_bias,
        seed_norm_weight,
        seed_norm_bias,
    )
    eps = _DEFAULT_EPS[norm] if norm is not None and norm_eps is None else norm_eps
    batch = keys.shape[0]
    acc = torch.promote_types(keys.dtype, torch.float32)  # query terms: float32 or wider

    if norm is not None:
        queries = _norm(queries.to(acc), norm, None, None, eps)
        keys = _norm(keys, norm, key_norm_weight, key_norm_bias, eps)

    if seeds is not None and synth_keys is not None and gate_logit is not None:  # FLARE++
        if norm is not None:
            seeds = _norm(seeds.to(acc), norm, seed_norm_weight, seed_norm_bias, eps)
            synth_keys = _norm(synth_keys, norm, None, None, eps)
        seeds = seeds.to(keys.dtype).expand(batch, -1, -1, -1)
        synth = synth_keys.transpose(1, 2)
        # 0. Synthesize: the seeds attend over the points; keys are the values.
        dynamic = _synth_encode(seeds, synth, scale, precision)
        gate = torch.sigmoid(gate_logit.to(acc)).view(1, -1, 1, 1)
        queries = queries.to(acc) + gate * dynamic.to(acc)

    queries = queries.to(keys.dtype).expand(batch, -1, -1, -1)

    # 1 + 2. Pool and read back (fuses dK accumulation in backward on CUDA).
    return _pool_and_read(queries, keys, values, scale, precision)


def _norm(x, norm, weight, bias, eps):
    """
    Apply per-head normalization over the last axis; parameters follow ``x``'s dtype.

    Parameters
    ----------
    x : torch.Tensor
        Input tensor.
    norm : {"rms", "layer"}
        Normalization kind.
    weight : torch.Tensor or None
        Optional scale parameter of shape ``(dim_head,)``.
    bias : torch.Tensor or None
        Optional shift parameter of shape ``(dim_head,)`` (layer norm only).
    eps : float
        Numerical stability epsilon.

    Returns
    -------
    torch.Tensor
        Normalized tensor with the shape and dtype of ``x``.
    """
    weight = None if weight is None else weight.to(x.dtype)
    if norm == "rms":
        return rms_norm(x, weight, eps=eps)
    bias = None if bias is None else bias.to(x.dtype)
    return layer_norm(x, weight, bias, eps=eps)


def _check(
    queries, keys, values, seeds, synth_keys, gate_logit, norm, key_w, key_b, seed_w, seed_b
) -> None:
    """
    Validate the optional FLARE++ and normalization arguments.

    Parameters
    ----------
    queries, keys, values : torch.Tensor
        Core FLARE attention operands.
    seeds, synth_keys, gate_logit : torch.Tensor or None
        Optional FLARE++ synthesis operands (must be supplied all together or none).
    norm : {"rms", "layer"} or None
        Optional per-head normalization kind.
    key_w, key_b, seed_w, seed_b : torch.Tensor or None
        Optional learned norm scale and shift parameters.
    """
    plus_args = (seeds, synth_keys, gate_logit)
    plus = all(a is not None for a in plus_args)
    if not plus and any(a is not None for a in plus_args):
        raise ValueError("FLARE++ needs all of seeds, synth_keys and gate_logit")
    if norm not in (None, "rms", "layer"):
        raise ValueError(f"norm must be 'rms', 'layer' or None, got {norm!r}")
    if norm is None and any(t is not None for t in (key_w, key_b, seed_w, seed_b)):
        raise ValueError("norm weights and biases need norm='rms' or 'layer'")
    if norm == "rms" and (key_b is not None or seed_b is not None):
        raise ValueError("norm='rms' has no bias")
    if not plus and (seed_w is not None or seed_b is not None):
        raise ValueError("seed norm parameters need FLARE++ seeds")
    heads, dim = keys.shape[2], keys.shape[3]
    for name, t in (("queries", queries), ("seeds", seeds)):
        if t is not None and (t.ndim != 4 or t.shape[1] != heads or t.shape[3] != dim):
            raise ValueError(f"{name} must be (B or 1, {heads}, S, {dim}), got {tuple(t.shape)}")
    if seeds is not None and seeds.shape[2] != queries.shape[2]:
        raise ValueError("seeds and queries must have the same number of queries")
    if synth_keys is not None and synth_keys.shape != keys.shape:
        raise ValueError("synth_keys must have the shape of keys")
    if gate_logit is not None and gate_logit.shape != (heads,):
        raise ValueError(f"gate_logit must have shape ({heads},), got {tuple(gate_logit.shape)}")
    for name, t in (
        ("key_norm_weight", key_w),
        ("key_norm_bias", key_b),
        ("seed_norm_weight", seed_w),
        ("seed_norm_bias", seed_b),
    ):
        if t is not None and t.shape != (dim,):
            raise ValueError(f"{name} must have shape ({dim},), got {tuple(t.shape)}")


class _SynthEncodeFn(torch.autograd.Function):
    """K == V encode: backward computes dK + dV in one pass without a separate add."""

    @staticmethod
    def forward(ctx, q, kv, scale: float, prec: str):
        """
        Run the ``K == V`` encode forward and save residuals for backward.

        Parameters
        ----------
        ctx : torch.autograd.function.FunctionCtx
            Autograd context.
        q, kv : torch.Tensor
            Queries ``(B, H, S, D)`` and shared keys/values ``(B, H, N, D)``.
        scale : float
            Attention scale.
        prec : str
            Resolved precision name.

        Returns
        -------
        torch.Tensor
            Pooled dynamic queries ``(B, H, S, D)``.
        """
        out, lse = attn_lse_reduce_impls(q, kv, kv, scale, prec)
        ctx.save_for_backward(q, kv, out, lse)
        ctx.scale = scale
        ctx.prec = prec
        return out

    @staticmethod
    def backward(ctx, grad_out):
        """
        Compute ``(dq, dk + dv)`` in one fused backend pass (or double backward).

        Parameters
        ----------
        ctx : torch.autograd.function.FunctionCtx
            Autograd context populated by ``forward``.
        grad_out : torch.Tensor or None
            Cotangent of the forward output.

        Returns
        -------
        tuple
            Gradients for ``(q, kv, scale, prec)``.
        """
        if grad_out is None:
            return None, None, None, None
        q, kv, out, lse = ctx.saved_tensors
        if torch.is_grad_enabled():  # double backward
            dq, dkv = _composite_vjp(
                lambda q_, kv_: attn_lse_reduce_impls.get("native").fn(
                    q_, kv_, kv_, ctx.scale, ctx.prec
                )[0],
                (q, kv),
                grad_out,
            )
            return dq, dkv, None, None
        dq, dkv = _lse_reduce_bwd_sum_kv(
            q, kv, out, lse, ctx.scale, grad_out.contiguous(), ctx.prec
        )
        return dq, dkv, None, None


class _PoolAndReadFn(torch.autograd.Function):
    """Pool + read-back: backward accumulates pass-1 dK directly into pass-2's dK."""

    @staticmethod
    def forward(ctx, q, k, v, scale: float, prec: str):
        """
        Run pool and read-back forwards and save residuals for backward.

        Parameters
        ----------
        ctx : torch.autograd.function.FunctionCtx
            Autograd context.
        q, k, v : torch.Tensor
            Queries ``(B, H, S, D)`` and token-major keys/values ``(B, N, H, D)``.
        scale : float
            Attention scale.
        prec : str
            Resolved precision name.

        Returns
        -------
        torch.Tensor
            Attended point features ``(B, N, H, D)``.
        """
        kt, vt = k.transpose(1, 2), v.transpose(1, 2)
        pooled, lse1 = attn_lse_reduce_impls(q, kt, vt, scale, prec)
        out, lse2 = attn_apply_impls(k, q, pooled, scale, prec)
        ctx.save_for_backward(q, k, v, pooled, lse1, out, lse2)
        ctx.scale = scale
        ctx.prec = prec
        return out

    @staticmethod
    def backward(ctx, grad_out):
        """
        Accumulate pass-1 ``dK`` directly into pass-2's ``dK`` buffer.

        Parameters
        ----------
        ctx : torch.autograd.function.FunctionCtx
            Autograd context populated by ``forward``.
        grad_out : torch.Tensor or None
            Cotangent of the forward output.

        Returns
        -------
        tuple
            Gradients for ``(q, k, v, scale, prec)``.
        """
        if grad_out is None:
            return None, None, None, None, None
        q, k, v, pooled, lse1, out, lse2 = ctx.saved_tensors
        if torch.is_grad_enabled():  # double backward

            def _native_two_pass(q_, k_, v_):
                p_, _ = attn_lse_reduce_impls.get("native").fn(
                    q_, k_.transpose(1, 2), v_.transpose(1, 2), ctx.scale, ctx.prec
                )
                return attn_apply_impls.get("native").fn(k_, q_, p_, ctx.scale, ctx.prec)[0]

            dq, dk, dv = _composite_vjp(_native_two_pass, (q, k, v), grad_out)
            return dq, dk, dv, None, None
        dk_apply, dq_apply, dpooled = _apply_route_backward(
            k, q, pooled, out, lse2, ctx.scale, grad_out.contiguous(), ctx.prec
        )
        # Pass-1 backward adds its dK directly into dk_apply (BHND view).
        dq_lse, dk_total, dv = _lse_reduce_bwd_accum_dk(
            q,
            k.transpose(1, 2),
            v.transpose(1, 2),
            pooled,
            lse1,
            ctx.scale,
            dpooled.contiguous(),
            ctx.prec,
            dk_apply.transpose(1, 2),
        )
        return dq_lse + dq_apply, dk_total.transpose(1, 2), dv.transpose(1, 2), None, None


def _fast_eager(*tensors: torch.Tensor) -> bool:
    """
    Report whether to use the fused eager CUDA backward autograd functions.

    Parameters
    ----------
    *tensors : torch.Tensor
        Attention operand tensors.

    Returns
    -------
    bool
        True for plain eager CUDA 16-bit/fp32 tensors with autograd enabled.
    """
    if (
        torch.compiler.is_compiling()
        or not torch.is_grad_enabled()
        or torch.is_inference_mode_enabled()
    ):
        return False
    # Detach check: _use_dispatcher returns True for compile, tracing, vmap,
    # dispatch modes, subclasses (ShardTensor/DTensor), or non-CUDA. Passing
    # detached views skips the requires_grad check inside _use_dispatcher.
    if _use_dispatcher(*(t.detach() for t in tensors)):
        return False
    t = tensors[0]
    return t.dtype in (torch.float16, torch.bfloat16, torch.float32)


def _synth_encode(seeds, synth, scale, precision):
    """
    Run the FLARE++ ``K == V`` synthesis encode (fused backward on eager CUDA).

    Parameters
    ----------
    seeds, synth : torch.Tensor
        Expanded seeds ``(B, H, S, D)`` and synthesis keys ``(B, H, N, D)``.
    scale : float or None
        Attention scale.
    precision : str or None
        Requested precision name.

    Returns
    -------
    torch.Tensor
        Dynamic query offset ``(B, H, S, D)``.
    """
    if _fast_eager(seeds, synth):
        s = float(synth.shape[-1] ** -0.5) if scale is None else float(scale)
        prec = _resolve("attn_lse_reduce", "lse_reduce", precision, None)
        return _SynthEncodeFn.apply(seeds, synth, s, prec)
    return attn_lse_reduce(seeds, synth, synth, scale=scale, precision=precision)


def _pool_and_read(queries, keys, values, scale, precision) -> torch.Tensor:
    """
    Run FLARE pool + read-back (fused ``dK`` accumulation on eager CUDA).

    Parameters
    ----------
    queries, keys, values : torch.Tensor
        Expanded queries ``(B, H, S, D)`` and token-major keys/values ``(B, N, H, D)``.
    scale : float or None
        Attention scale.
    precision : str or None
        Requested precision name.

    Returns
    -------
    torch.Tensor
        Attended point features ``(B, N, H, D)``.
    """
    if _fast_eager(queries, keys, values):
        s = float(keys.shape[-1] ** -0.5) if scale is None else float(scale)
        prec_lse = _resolve("attn_lse_reduce", "lse_reduce", precision, None)
        prec_app = _resolve("attn_apply", "apply", precision, None)
        if prec_lse == prec_app:
            fused: torch.Tensor = _PoolAndReadFn.apply(queries, keys, values, s, prec_lse)
            return fused
    pooled = attn_lse_reduce(
        queries, keys.transpose(1, 2), values.transpose(1, 2), scale=scale, precision=precision
    )
    out: torch.Tensor = attn_apply(keys, queries, pooled, scale=scale, precision=precision)
    return out
