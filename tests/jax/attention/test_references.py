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


"""The JAX slice ops and reference compositions against the torch reference
layers with the same weights: values, gradients, jit."""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
torch = pytest.importorskip("torch")

import jax.numpy as jnp  # noqa: E402

from physicsnemo_ops.jax import (  # noqa: E402
    attn_apply,
    slice_attn_flash_encode,
    slice_attn_softmax_reduce,
)
from physicsnemo_ops.jax.attention.flare_attention import flare_attention  # noqa: E402
from physicsnemo_ops.jax.attention.physics_attention import slice_attention  # noqa: E402
from physicsnemo_ops.torch.attention.flare_attention import (  # noqa: E402
    flare_attention as torch_flare,
)
from physicsnemo_ops.torch.attention.physics_attention import (  # noqa: E402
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
