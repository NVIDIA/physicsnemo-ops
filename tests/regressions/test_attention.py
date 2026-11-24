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

"""Regression tests for fixed bugs in the attention ops."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def no_backend(monkeypatch):
    """Run the frontends' own implementations (the bugs below are in those)."""
    monkeypatch.setenv("PNO_IMPL", "-backend")


jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

import physicsnemo_ops.jax as pj  # noqa: E402
import physicsnemo_ops.torch as pt  # noqa: E402

pytestmark = [pytest.mark.jax, pytest.mark.torch]

from physicsnemo_ops.torch.attention.physics_attention import slice_attention  # noqa: E402

sdpa = torch.nn.functional.scaled_dot_product_attention


@pytest.fixture
def x64():
    """Enable 64-bit JAX types for one test."""
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", False)


def rand(*shape, seed=0, dtype=torch.float64):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=dtype)


def test_jax_attention_keeps_float64_accuracy(no_backend, x64):
    q, k, v = rand(1, 2, 8, 16), rand(1, 2, 40, 16, seed=1), rand(1, 2, 40, 16, seed=2)
    want = sdpa(q, k, v).numpy()
    got = pj.attn_sdpa(*(jnp.asarray(t.numpy()) for t in (q, k, v)), precision="ieee")
    assert got.dtype == jnp.float64
    assert float(np.abs(np.asarray(got) - want).max()) < 1e-12


def test_torch_composite_backward_of_bfloat16_matches_float64(no_backend):
    q, k, v = (
        (4 * rand(1, 2, s, 16, seed=i)).bfloat16().requires_grad_(True)
        for i, s in enumerate((8, 200, 200))
    )
    got = torch.autograd.grad(pt.attn_lse_reduce(q, k, v).float().square().sum(), (q, k, v))
    ref = [t.detach().double().requires_grad_(True) for t in (q, k, v)]
    want = torch.autograd.grad(sdpa(*ref).square().sum(), ref)
    for name, g, w in zip("qkv", got, want, strict=True):
        assert float((g.double() - w).abs().max() / w.abs().max()) < 2e-2, name


def test_torch_composite_backward_of_float16_is_finite(no_backend):
    q = torch.full((1, 1, 4, 64), 32.0, dtype=torch.float16, requires_grad=True)
    k = torch.full((1, 1, 6, 64), 32.0, dtype=torch.float16, requires_grad=True)
    v = rand(1, 1, 6, 64).half().requires_grad_(True)
    out = pt.attn_lse_reduce(q, k, v)
    assert bool(torch.isfinite(out).all())
    grads = torch.autograd.grad(out.float().sum(), (q, k, v))
    assert all(bool(torch.isfinite(g).all()) for g in grads)


def test_torch_slice_attention_with_16_bit_features_and_float32_weights(no_backend):
    x_mid, fx_mid = rand(1, 50, 2, 8).bfloat16(), rand(1, 50, 2, 8, seed=1).bfloat16()
    weights = (
        rand(4, 8, seed=2).float(),
        rand(4, seed=3).float(),
        torch.ones(2),
        rand(24, 8, seed=4).float(),
    )
    out = slice_attention(x_mid, fx_mid, *weights)
    assert out.dtype == torch.bfloat16 and out.shape == x_mid.shape


def test_torch_softmax_reduce_keeps_float64_accuracy_with_a_scale(no_backend):
    logits, fx, scale = (
        rand(1, 30, 2, 5),
        rand(1, 30, 2, 7, seed=1),
        torch.tensor([0.3, 1.7], dtype=torch.float64),
    )
    token, norm = pt.slice_attn_softmax_reduce(logits, fx, scale=scale)
    w = torch.softmax(logits * scale[:, None], -1)
    assert float((token - torch.einsum("bnhs,bnhd->bhsd", w, fx)).abs().max()) < 1e-12
    assert float((norm - w.sum(1)).abs().max()) < 1e-12


def test_torch_flash_encode_keeps_float32_parameter_gradients(no_backend):
    x_mid, fx_mid = rand(1, 60, 2, 8).bfloat16(), rand(1, 60, 2, 8, seed=1).bfloat16()
    w_slice = rand(5, 8, seed=2).float().requires_grad_(True)
    acc, _ = pt.slice_attn_flash_encode(x_mid, fx_mid, w_slice, torch.zeros(5), torch.ones(2))
    acc.sum().backward()
    rounded = w_slice.grad.bfloat16().float()
    assert bool((rounded != w_slice.grad).any()), "every gradient entry is a bfloat16 value"
