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

"""Attention family benchmarks: ours vs torch SDPA, forward and fwd+bwd.

Three ops: attn_sdpa (self-attention), attn_lse_reduce (FLARE pass 1: latent
queries over the tokens) and attn_apply (FLARE pass 2: tokens over the
latents). The torch peer is F.scaled_dot_product_attention. Forward-only and
forward+backward are reported separately.

``pno`` is the default route. FLARE-sized shapes (``flare1`` / ``flare2``:
B=1, H=8, N=200k, S=256, D=32, scale 1) are added next to the D=64 defaults.
"""

from __future__ import annotations

import _data as data
import pytest

_DTYPES = ["float32", "bfloat16"] if data.FULL else ["float32"]
_SDPA_N = 16384
_BIG_N = 1_000_000 if data.FULL else 300_000
_H, _D, _S = 8, 64, 64
_SCALE = 0.125
# The FLARE row (200k tokens, 256 latents, D=32).
_FLARE_N, _FLARE_H, _FLARE_S, _FLARE_D = 200_000, 8, 256, 32


def _tensors(kind: str, dtype_name: str):
    """
    Build the operand set for one attention shape.

    Parameters
    ----------
    kind : str
        One of ``_KINDS``.
    dtype_name : str
        Torch dtype attribute name.

    Returns
    -------
    tuple of torch.Tensor
        The three operands on CUDA.
    """
    import torch

    dtype = getattr(torch, dtype_name)
    gen = torch.Generator().manual_seed(11)

    def r(*shape):
        return torch.randn(*shape, generator=gen).to(dtype).cuda()

    if kind == "sdpa":
        return r(1, _H, _SDPA_N, _D), r(1, _H, _SDPA_N, _D), r(1, _H, _SDPA_N, _D)
    if kind == "lse_reduce":
        return r(1, _H, _S, _D), r(1, _H, _BIG_N, _D), r(1, _H, _BIG_N, _D)
    if kind == "flare1":
        # pass 1: batch-expanded latents as queries, k/v as permuted views of a
        # token-major projection, scale 1.0.
        qg = r(_FLARE_H, _FLARE_S, _FLARE_D)
        k = r(1, _FLARE_N, _FLARE_H, _FLARE_D).permute(0, 2, 1, 3)
        v = r(1, _FLARE_N, _FLARE_H, _FLARE_D).permute(0, 2, 1, 3)
        return qg, k, v
    if kind == "flare2":
        # pass 2: tokens attend over the latents, output token-major.
        k = r(1, _FLARE_N, _FLARE_H, _FLARE_D)
        qg = r(_FLARE_H, _FLARE_S, _FLARE_D)
        z = r(1, _FLARE_H, _FLARE_S, _FLARE_D)
        return k, qg, z
    return r(1, _BIG_N, _H, _D), r(1, _H, _S, _D), r(1, _H, _S, _D)


def _ours(kind: str):
    """
    Look up the physicsnemo-ops torch entry point for a shape.

    Parameters
    ----------
    kind : str
        One of ``_KINDS``.

    Returns
    -------
    callable
        ``fn(a, b, c)`` computing the attention forward.
    """
    from physicsnemo_ops import torch as pno_torch

    if kind == "flare1":

        def pass1(qg, k, v):
            q = qg.unsqueeze(0).expand(k.shape[0], *qg.shape)
            return pno_torch.attn_lse_reduce(q, k, v, scale=1.0)

        return pass1
    if kind == "flare2":

        def pass2(k, qg, z):
            keys = qg.unsqueeze(0).expand(k.shape[0], *qg.shape)
            return pno_torch.attn_apply(k, keys, z, scale=1.0)

        return pass2
    fn = {
        "sdpa": pno_torch.attn_sdpa,
        "lse_reduce": pno_torch.attn_lse_reduce,
        "apply": pno_torch.attn_apply,
    }[kind]
    return lambda a, b, c: fn(a, b, c, scale=_SCALE)


def _torch_peer(kind: str):
    """
    Build the torch SDPA peer for a shape.

    Parameters
    ----------
    kind : str
        One of ``_KINDS``.

    Returns
    -------
    callable
        ``fn(a, b, c)`` computing the same attention with torch.
    """
    import torch.nn.functional as F

    if kind == "apply":
        return lambda a, b, c: F.scaled_dot_product_attention(
            a.permute(0, 2, 1, 3), b, c, scale=_SCALE
        ).permute(0, 2, 1, 3)
    if kind == "flare1":
        return lambda qg, k, v: F.scaled_dot_product_attention(
            qg.unsqueeze(0).expand(k.shape[0], *qg.shape), k, v, scale=1.0
        )
    if kind == "flare2":
        return lambda k, qg, z: F.scaled_dot_product_attention(
            k.permute(0, 2, 1, 3), qg.unsqueeze(0).expand(k.shape[0], *qg.shape), z, scale=1.0
        ).permute(0, 2, 1, 3)
    return lambda a, b, c: F.scaled_dot_product_attention(a, b, c, scale=_SCALE)


_KINDS = ["sdpa", "lse_reduce", "apply", "flare1", "flare2"]
_IMPLS = ["pno", "torch-sdpa"]


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("impl", _IMPLS)
def bench_forward(gpu_bench, impl, kind, dtype):
    a, b, c = _tensors(kind, dtype)
    fn = _torch_peer(kind) if impl == "torch-sdpa" else _ours(kind)
    gpu_bench(lambda: fn(a, b, c), group=f"attention/{kind}/fwd")


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("impl", _IMPLS)
def bench_forward_backward(gpu_bench, impl, kind, dtype):
    import torch

    a, b, c = _tensors(kind, dtype)
    fn = _torch_peer(kind) if impl == "torch-sdpa" else _ours(kind)

    def run():
        ts = [t.detach().requires_grad_(True) for t in (a, b, c)]
        out = fn(*ts)
        out.backward(torch.ones_like(out))

    gpu_bench(run, group=f"attention/{kind}/fwd_bwd")


# ---------------------------------------------------------------------------
# Slice attention (Transolver) reduce: the default route ("pno"; fp32 via
# precision="tf32") against the eager torch composite ("torch").
# ---------------------------------------------------------------------------
_SLICE_N = 200_000 if data.FULL else 100_000
_SLICE_SHAPES = [(8, 64, 32), (8, 128, 44)] if data.FULL else [(8, 64, 32)]


def _slice_tensors(dtype_name: str, shape):
    """
    Build slice-attention operands (logits, fx, bias) on CUDA.

    Parameters
    ----------
    dtype_name : str
        Torch dtype attribute name.
    shape : tuple of int
        ``(heads, slices, dim_head)``.

    Returns
    -------
    tuple of torch.Tensor
        ``(logits, fx, bias)``.
    """
    import torch

    dtype = getattr(torch, dtype_name)
    heads, slices, dim = shape
    gen = torch.Generator().manual_seed(23)

    def r(*s):
        return torch.randn(*s, generator=gen).to(dtype).cuda()

    return r(1, _SLICE_N, heads, slices), r(1, _SLICE_N, heads, dim), r(heads, slices)


def _slice_impl(impl: str):
    """
    Resolve a slice-reduce implementation to ``fn(logits, fx, bias)``.

    Parameters
    ----------
    impl : str
        ``"pno"`` or ``"torch"``.

    Returns
    -------
    callable
        Returns ``(token_partial, norm_partial, weights)``.
    """
    import torch

    if impl == "torch":

        def torch_fn(logits, fx, bias):
            w = torch.softmax(logits.float() + bias.float(), dim=-1)
            tok = torch.einsum("bnhs,bnhd->bhsd", w, fx.float())
            return tok, w.sum(1), w.to(logits.dtype)

        return torch_fn

    from physicsnemo_ops.torch import slice_attn_softmax_reduce

    def pno_fn(logits, fx, bias):
        return slice_attn_softmax_reduce(logits, fx, bias, return_weights=True, precision="tf32")

    return pno_fn


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("shape", _SLICE_SHAPES, ids=lambda s: "h{}s{}d{}".format(*s))
@pytest.mark.parametrize("impl", ["pno", "torch"])
def bench_slice_reduce_forward(gpu_bench, impl, shape, dtype):
    logits, fx, bias = _slice_tensors(dtype, shape)
    fn = _slice_impl(impl)
    gpu_bench(lambda: fn(logits, fx, bias), group="attention/slice_reduce/fwd")


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("shape", _SLICE_SHAPES, ids=lambda s: "h{}s{}d{}".format(*s))
@pytest.mark.parametrize("impl", ["pno", "torch"])
def bench_slice_reduce_forward_backward(gpu_bench, impl, shape, dtype):
    logits, fx, bias = _slice_tensors(dtype, shape)
    fn = _slice_impl(impl)

    def run():
        ts = [t.detach().requires_grad_(True) for t in (logits, fx, bias)]
        tok, norm, w = fn(*ts)
        (tok.sum() + norm.sum() + w.float().sum()).backward()

    gpu_bench(run, group="attention/slice_reduce/fwd_bwd")
