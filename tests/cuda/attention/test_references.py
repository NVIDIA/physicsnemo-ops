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


"""The CuPy attention ops added for parity with torch, and the CuPy reference
compositions, against the torch frontend on the same arrays."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
cupy = pytest.importorskip("cupy")

import physicsnemo_ops.cuda as pc
import physicsnemo_ops.torch as pt
from physicsnemo_ops.cuda.attention.flare_attention import flare_attention
from physicsnemo_ops.cuda.attention.physics_attention import slice_attention
from physicsnemo_ops.torch.attention.flare_attention import (
    flare_attention as torch_flare,
)
from physicsnemo_ops.torch.attention.physics_attention import (
    slice_attention as torch_slice,
)

pytestmark = [pytest.mark.gpu, pytest.mark.torch]

B, N, H, D, S = 2, 3001, 4, 16, 8


def rand(*shape, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, generator=gen, device="cuda")


def to_cupy(t):
    return cupy.from_dlpack(t.detach().contiguous())


def close(got, want, tol=2e-3):
    got = torch.from_dlpack(got).float()
    want = want.detach().float()
    assert got.shape == want.shape
    assert (got - want).abs().max() <= tol * want.abs().max()


def test_ops_match_torch():
    kq, keys, values = rand(B, N, H, D), rand(B, H, S, D, seed=1), rand(B, H, S, D, seed=2)
    key_bias = rand(1, H, S, seed=3)
    close(
        pc.attn_apply(*map(to_cupy, (kq, keys, values)), scale=0.5, key_bias=to_cupy(key_bias)),
        pt.attn_apply(kq, keys, values, scale=0.5, key_bias=key_bias),
    )
    logits, fx, bias = rand(B, N, H, S, seed=4), rand(B, N, H, D, seed=5), rand(H, S, seed=6)
    scale = torch.linspace(0.5, 2.0, H, device="cuda")
    got = pc.slice_attn_softmax_reduce(
        *map(to_cupy, (logits, fx, bias)), scale=to_cupy(scale), return_weights=True
    )
    want = pt.slice_attn_softmax_reduce(logits, fx, bias, scale=scale, return_weights=True)
    for g, w in zip(got, want, strict=True):
        close(g, w)
    w_slice, b_slice = rand(S, D, seed=7) * 0.3, rand(S, seed=8) * 0.1
    got = pc.slice_attn_flash_encode(*map(to_cupy, (kq, fx, w_slice, b_slice, scale)))
    want = pt.slice_attn_flash_encode(kq, fx, w_slice, b_slice, scale)
    for g, w in zip(got, want, strict=True):
        close(g, w)


def test_slice_attention_matches_torch_reference():
    tensors = (
        rand(B, N, H, D),
        rand(B, N, H, D, seed=1),
        rand(S, D, seed=2) * 0.3,
        rand(S, seed=3) * 0.1,
        torch.tensor([2.0, 1.4, 0.7, 0.2], device="cuda"),
        rand(3 * D, D, seed=4) * 0.25,
    )
    close(slice_attention(*map(to_cupy, tensors)), torch_slice(*tensors))


@pytest.mark.parametrize("scale", [None, 1.0])
def test_flare_attention_matches_torch_reference(scale):
    queries, keys, values = rand(1, H, S, D), rand(B, N, H, D, seed=1), rand(B, N, H, D, seed=2)
    close(
        flare_attention(*map(to_cupy, (queries, keys, values)), scale=scale),
        torch_flare(queries, keys, values, scale=scale),
    )


# FLARE++ (Puri et al., arXiv 2608.11519): queries synthesized from the input.


def plain_sdpa(q, k, v, scale=None):
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    logits = q @ k.swapaxes(-1, -2) * scale
    w = cupy.exp(logits - logits.max(-1, keepdims=True))
    return w / w.sum(-1, keepdims=True) @ v


def plain_norm(x, norm, weight=None, bias=None):
    """Per-head norm over D in plain CuPy, with the default epsilons."""
    if norm == "layer":
        x = x - x.mean(-1, keepdims=True)
    eps = 1e-6 if norm == "rms" else 1e-5
    y = x / cupy.sqrt((x * x).mean(-1, keepdims=True) + eps)
    y = y if weight is None else y * weight
    return y if bias is None else y + bias


def plain_plus(q, k, v, seeds, synth, gate, kw=None, kb=None, sw=None, sb=None, norm="rms",
               scale=None):  # fmt: skip
    """FLARE++ in plain CuPy: synthesis, gated anchor, then FLARE's two steps."""
    b = k.shape[0]
    k = plain_norm(k, norm, kw, kb).transpose(0, 2, 1, 3)
    synth = plain_norm(synth, norm).transpose(0, 2, 1, 3)
    seeds = plain_norm(seeds, norm, sw, sb).repeat(b, axis=0)
    gate = (1 / (1 + cupy.exp(-gate))).reshape(1, -1, 1, 1)
    q = plain_norm(q, norm) + gate * plain_sdpa(seeds, synth, synth, scale)
    pooled = plain_sdpa(q, k, v.transpose(0, 2, 1, 3), scale)
    return plain_sdpa(k, q, pooled, scale).transpose(0, 2, 1, 3)


def make_plus(norm="rms"):
    """FLARE++ CuPy inputs: shared anchor and seeds; None for the rms biases."""
    shapes = [(1, H, S, D), (B, N, H, D), (B, N, H, D), (1, H, S, D), (B, N, H, D), (H,)]
    shapes += [(D,)] * 4
    out = [to_cupy(rand(*s, seed=i)) for i, s in enumerate(shapes)]
    out[6], out[8] = 1 + 0.5 * out[6], 1 + 0.5 * out[8]  # norm scales near 1
    if norm == "rms":
        out[7] = out[9] = None
    return tuple(out)


@pytest.mark.parametrize("norm", ["rms", "layer"])
@pytest.mark.parametrize("scale", [None, 1.0])
def test_flare_plus_matches_plain_cupy(norm, scale):
    q, k, v, seeds, synth, gate, kw, kb, sw, sb = inputs = make_plus(norm)
    got = flare_attention(
        q, k, v, seeds=seeds, synth_keys=synth, gate_logit=gate, norm=norm,
        key_norm_weight=kw, key_norm_bias=kb, seed_norm_weight=sw, seed_norm_bias=sb,
        scale=scale, precision="ieee",
    )  # fmt: skip
    close(got, torch.from_dlpack(plain_plus(*inputs, norm=norm, scale=scale)))


def test_flare_norm_without_seeds_is_normalized_flare():
    q, k, v, *_, kw, _, _, _ = make_plus()
    got = flare_attention(q, k, v, norm="rms", key_norm_weight=kw, precision="ieee")
    want = flare_attention(plain_norm(q, "rms"), plain_norm(k, "rms", kw), v, precision="ieee")
    close(got, torch.from_dlpack(want))


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"seeds": "q"}, "all of seeds"),
        ({"norm": "batch"}, "norm must be"),
        ({"key_norm_weight": "w"}, "need norm"),
        ({"norm": "rms", "key_norm_bias": "w"}, "no bias"),
        ({"norm": "rms", "seed_norm_weight": "w"}, "need FLARE"),
        ({"norm": "rms", "key_norm_weight": "q"}, "key_norm_weight must have shape"),
    ],
)
def test_flare_plus_rejects_bad_arguments(kwargs, match):
    q, k, v = make_plus()[:3]
    kwargs = {
        key: {"q": q, "w": cupy.ones(D, cupy.float32)}.get(val, val) for key, val in kwargs.items()
    }
    with pytest.raises(ValueError, match=match):
        flare_attention(q, k, v, **kwargs)
