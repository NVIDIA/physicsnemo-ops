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


"""The JAX slice ops and reference compositions against the torch reference
layers with the same weights: values, gradients, jit."""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest

jax = pytest.importorskip("jax")
torch = pytest.importorskip("torch")

import jax.numpy as jnp

from physicsnemo_ops.jax import (
    attn_apply,
    slice_attn_flash_encode,
    slice_attn_softmax_reduce,
)
from physicsnemo_ops.jax.attention.flare_attention import flare_attention
from physicsnemo_ops.jax.attention.physics_attention import slice_attention
from physicsnemo_ops.torch.attention.flare_attention import (
    flare_attention as torch_flare,
)
from physicsnemo_ops.torch.attention.physics_attention import (
    slice_attention as torch_slice,
)

pytestmark = [pytest.mark.jax, pytest.mark.torch]

B, N, H, D, S = 2, 300, 4, 16, 8
TOL = {"rtol": 2e-3, "atol": 2e-4}  # float32, and the default tf32 precision on a GPU


def rand(*shape, seed=0):
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


def close(got, want):
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), **TOL)


def test_slice_ops_match_plain_math():
    logits, fx, x = rand(B, N, H, S), rand(B, N, H, D, seed=1), rand(B, N, H, D, seed=2)
    bias, scale = rand(H, S, seed=3), np.linspace(0.5, 2.0, H, dtype=np.float32)
    w = jax.nn.softmax(jnp.asarray(logits) * scale[:, None] + bias, axis=-1)
    tok, norm, weights = slice_attn_softmax_reduce(
        jnp.asarray(logits),
        jnp.asarray(fx),
        jnp.asarray(bias),
        scale=jnp.asarray(scale),
        return_weights=True,
    )
    close(tok, jnp.einsum("bnhs,bnhd->bhsd", w, fx))
    close(norm, w.sum(1))
    close(weights, w)

    w_slice, b_slice = rand(S, D, seed=4) * 0.3, rand(S, seed=5) * 0.1
    p = jax.nn.softmax((jnp.asarray(x) @ w_slice.T + b_slice) * scale[:, None], axis=-1)
    acc, colsum = slice_attn_flash_encode(*map(jnp.asarray, (x, fx, w_slice, b_slice, scale)))
    close(acc, jnp.einsum("bnhs,bnhd->bhsd", p, fx))
    close(colsum, p.sum(1))


def test_attn_apply_key_bias():
    kq, keys, values = rand(B, N, H, D), rand(B, H, S, D, seed=1), rand(B, H, S, D, seed=2)
    key_bias = rand(1, H, S, seed=3)
    want = jnp.einsum(
        "bnhs,bhsd->bnhd",
        jax.nn.softmax(jnp.einsum("bnhd,bhsd->bnhs", kq, keys) * 0.5 + key_bias[:, None], -1),
        values,
    )
    got = attn_apply(*map(jnp.asarray, (kq, keys, values)), scale=0.5, key_bias=key_bias)
    close(got, want)


def test_slice_attention_matches_torch_reference():
    names = ("x_mid", "fx_mid", "slice_weight", "slice_bias", "inv_tau", "qkv_weight")
    arrays = (
        rand(B, N, H, D),
        rand(B, N, H, D, seed=1),
        rand(S, D, seed=2) * 0.3,
        rand(S, seed=3) * 0.1,
        np.array([2.0, 1.4, 0.7, 0.2], dtype=np.float32),
        rand(3 * D, D, seed=4) * 0.25,
    )
    tensors = [torch.from_numpy(a).requires_grad_(True) for a in arrays]
    want = torch_slice(*tensors, precision="ieee")
    t_grads = torch.autograd.grad(want.square().sum(), tensors)

    def fn(*args):
        return slice_attention(*args, precision="ieee")

    args = tuple(map(jnp.asarray, arrays))
    close(fn(*args), want.detach().numpy())
    close(jax.jit(fn)(*args), want.detach().numpy())
    j_grads = jax.grad(lambda *a: (fn(*a) ** 2).sum(), argnums=tuple(range(6)))(*args)
    for name, got, want_g in zip(names, j_grads, t_grads, strict=True):
        w_np = want_g.numpy()
        assert np.abs(np.asarray(got) - w_np).max() <= 5e-3 * np.abs(w_np).max(), name


@pytest.mark.parametrize("scale", [None, 1.0])
def test_flare_attention_matches_torch_reference(scale):
    queries, keys, values = rand(1, H, S, D), rand(B, N, H, D, seed=1), rand(B, N, H, D, seed=2)
    want = torch_flare(
        *(torch.from_numpy(a) for a in (queries, keys, values)), scale=scale, precision="ieee"
    ).numpy()

    def fn(q, k, v):
        return flare_attention(q, k, v, scale=scale, precision="ieee")

    args = tuple(map(jnp.asarray, (queries, keys, values)))
    close(fn(*args), want)
    close(jax.jit(fn)(*args), want)
    grads = jax.grad(lambda *a: (fn(*a) ** 2).sum(), argnums=(0, 1, 2))(*args)
    assert all(bool(jnp.isfinite(g).all()) for g in grads)


# FLARE++ (Puri et al., arXiv 2608.11519): queries synthesized from the input.


def plain_sdpa(q, k, v, scale=None):
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    mm = partial(jnp.matmul, precision="highest")  # not tf32 on a GPU
    return mm(jax.nn.softmax(mm(q, jnp.swapaxes(k, -1, -2)) * scale, axis=-1), v)


def plain_norm(x, norm, weight=None, bias=None):
    """Per-head norm over D in plain jnp, with the default epsilons."""
    if norm == "layer":
        x = x - x.mean(-1, keepdims=True)
    eps = 1e-6 if norm == "rms" else 1e-5
    y = x / jnp.sqrt((x * x).mean(-1, keepdims=True) + eps)
    y = y if weight is None else y * weight
    return y if bias is None else y + bias


def plain_plus(q, k, v, seeds, synth, gate, kw=None, kb=None, sw=None, sb=None, norm="rms",
               scale=None):  # fmt: skip
    """FLARE++ in plain jnp: synthesis, gated anchor, then FLARE's two steps."""
    b = k.shape[0]
    k = plain_norm(k, norm, kw, kb).transpose(0, 2, 1, 3)
    synth = plain_norm(synth, norm).transpose(0, 2, 1, 3)
    seeds = jnp.broadcast_to(plain_norm(seeds, norm, sw, sb), (b, *seeds.shape[1:]))
    gate = jax.nn.sigmoid(gate).reshape(1, -1, 1, 1)
    q = plain_norm(q, norm) + gate * plain_sdpa(seeds, synth, synth, scale)
    pooled = plain_sdpa(q, k, v.transpose(0, 2, 1, 3), scale)
    return plain_sdpa(k, q, pooled, scale).transpose(0, 2, 1, 3)


def make_plus(norm="rms"):
    """FLARE++ inputs: shared anchor and seeds; None for the rms biases."""
    shapes = [(1, H, S, D), (B, N, H, D), (B, N, H, D), (1, H, S, D), (B, N, H, D), (H,)]
    shapes += [(D,)] * 4
    out = [jnp.asarray(rand(*s, seed=i)) for i, s in enumerate(shapes)]
    out[6], out[8] = 1 + 0.5 * out[6], 1 + 0.5 * out[8]  # norm scales near 1
    if norm == "rms":
        out[7] = out[9] = None
    return tuple(out)


def call_plus(inputs, norm="rms", **kw):
    q, k, v, seeds, synth, gate, kw_, kb, sw, sb = inputs
    return flare_attention(
        q, k, v, seeds=seeds, synth_keys=synth, gate_logit=gate, norm=norm,
        key_norm_weight=kw_, key_norm_bias=kb, seed_norm_weight=sw, seed_norm_bias=sb, **kw,
    )  # fmt: skip


@pytest.mark.parametrize("norm", ["rms", "layer"])
@pytest.mark.parametrize("scale", [None, 1.0])
def test_flare_plus_matches_plain_jax(norm, scale):
    inputs = make_plus(norm)
    want = plain_plus(*inputs, norm=norm, scale=scale)
    close(call_plus(inputs, norm, scale=scale, precision="ieee"), want)
    close(jax.jit(lambda *a: call_plus(a, norm, scale=scale, precision="ieee"))(*inputs), want)


@pytest.mark.parametrize("norm", ["rms", "layer"])
def test_flare_plus_gradients_match_plain_jax(norm):
    inputs = make_plus(norm)
    argnums = tuple(i for i, t in enumerate(inputs) if t is not None)

    def loss(f):
        return lambda *a: (f(*a) ** 2).sum()

    got = jax.grad(loss(lambda *a: call_plus(a, norm, precision="ieee")), argnums)(*inputs)
    want = jax.grad(loss(lambda *a: plain_plus(*a, norm=norm)), argnums)(*inputs)
    for i, g, w in zip(argnums, got, want, strict=True):
        w = np.asarray(w)
        assert np.abs(np.asarray(g) - w).max() <= 5e-3 * np.abs(w).max(), i


def test_flare_norm_without_seeds_is_normalized_flare():
    q, k, v, *_, kw, _, _, _ = make_plus()
    got = flare_attention(q, k, v, norm="rms", key_norm_weight=kw, precision="ieee")
    want = flare_attention(plain_norm(q, "rms"), plain_norm(k, "rms", kw), v, precision="ieee")
    close(got, want)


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
    kwargs = {key: {"q": q, "w": jnp.ones(D)}.get(val, val) for key, val in kwargs.items()}
    with pytest.raises(ValueError, match=match):
        flare_attention(q, k, v, **kwargs)
