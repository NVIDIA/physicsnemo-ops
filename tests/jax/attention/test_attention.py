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

"""JAX frontend tests for the attention family: jit, grad, vmap."""

import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from physicsnemo_ops.jax import attn_apply, attn_lse_reduce, attn_sdpa

B, H, NQ, NKV, S, D = 1, 2, 48, 517, 32, 64
SCALE = 0.125

gpu = pytest.mark.skipif(
    jax.default_backend() not in ("gpu", "cuda"), reason="requires a CUDA jax backend"
)


def _bhnd_inputs(key):
    kq, kk, kv = jax.random.split(key, 3)
    q = jax.random.normal(kq, (B, H, NQ, D), dtype=jnp.float32)
    k = jax.random.normal(kk, (B, H, NKV, D), dtype=jnp.float32)
    v = jax.random.normal(kv, (B, H, NKV, D), dtype=jnp.float32)
    return q, k, v


def _bhnd_reference(q, k, v, scale):
    logits = jnp.einsum("bhsd,bhnd->bhsn", q, k) * scale
    w = jax.nn.softmax(logits, axis=-1)
    return jnp.einsum("bhsn,bhnd->bhsd", w, v)


@gpu
@pytest.mark.gpu
@pytest.mark.parametrize("fn", [attn_sdpa, attn_lse_reduce])
def test_jax_bhnd_jit_matches_reference(fn):
    q, k, v = _bhnd_inputs(jax.random.PRNGKey(0))
    out = jax.jit(lambda a, b, c: fn(a, b, c, scale=SCALE))(q, k, v)
    ref = _bhnd_reference(q, k, v, SCALE)
    assert jnp.max(jnp.abs(out - ref)) / jnp.max(jnp.abs(ref)) < 2e-3


@gpu
@pytest.mark.gpu
def test_jax_apply_jit_matches_reference():
    key = jax.random.PRNGKey(1)
    kq = jax.random.normal(key, (B, NKV, H, D), dtype=jnp.float32)
    keys = jax.random.normal(key, (B, H, S, D), dtype=jnp.float32)
    values = jax.random.normal(key, (B, H, S, D), dtype=jnp.float32)
    out = jax.jit(lambda a, b, c: attn_apply(a, b, c, scale=SCALE))(kq, keys, values)
    logits = jnp.einsum("bnhd,bhsd->bnhs", kq, keys) * SCALE
    ref = jnp.einsum("bnhs,bhsd->bnhd", jax.nn.softmax(logits, -1), values)
    assert jnp.max(jnp.abs(out - ref)) / jnp.max(jnp.abs(ref)) < 2e-3


@gpu
@pytest.mark.gpu
@pytest.mark.parametrize("fn", [attn_sdpa, attn_lse_reduce])
def test_jax_bhnd_grad(fn):
    q, k, v = _bhnd_inputs(jax.random.PRNGKey(2))

    def loss(a, b, c):
        return jnp.sum(jnp.tanh(fn(a, b, c, scale=SCALE)))

    def loss_ref(a, b, c):
        return jnp.sum(jnp.tanh(_bhnd_reference(a, b, c, SCALE)))

    grads = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(q, k, v)
    refs = jax.grad(loss_ref, argnums=(0, 1, 2))(q, k, v)
    for g, r in zip(grads, refs, strict=True):
        assert jnp.max(jnp.abs(g - r)) / (jnp.max(jnp.abs(r)) + 1e-9) < 5e-3


@gpu
@pytest.mark.gpu
def test_jax_apply_grad():
    key = jax.random.PRNGKey(3)
    kq = jax.random.normal(key, (B, NKV, H, D), dtype=jnp.float32)
    keys = jax.random.normal(key, (B, H, S, D), dtype=jnp.float32)
    values = jax.random.normal(key, (B, H, S, D), dtype=jnp.float32)

    def loss(a, b, c):
        return jnp.sum(jnp.tanh(attn_apply(a, b, c, scale=SCALE)))

    def loss_ref(a, b, c):
        logits = jnp.einsum("bnhd,bhsd->bnhs", a, b) * SCALE
        return jnp.sum(jnp.tanh(jnp.einsum("bnhs,bhsd->bnhd", jax.nn.softmax(logits, -1), c)))

    grads = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(kq, keys, values)
    refs = jax.grad(loss_ref, argnums=(0, 1, 2))(kq, keys, values)
    for g, r in zip(grads, refs, strict=True):
        assert jnp.max(jnp.abs(g - r)) / (jnp.max(jnp.abs(r)) + 1e-9) < 5e-3


@gpu
@pytest.mark.gpu
def test_jax_bhnd_vmap():
    keys_ = jax.random.split(jax.random.PRNGKey(4), 3)
    bsz = 3
    q = jax.random.normal(keys_[0], (bsz, B, H, NQ, D), dtype=jnp.float32)
    k = jax.random.normal(keys_[1], (bsz, B, H, NKV, D), dtype=jnp.float32)
    v = jax.random.normal(keys_[2], (bsz, B, H, NKV, D), dtype=jnp.float32)

    def f(a, b, c):
        return attn_sdpa(a, b, c, scale=SCALE)

    out = jax.jit(jax.vmap(f))(q, k, v)
    ref = jnp.stack([f(q[i], k[i], v[i]) for i in range(bsz)])
    assert jnp.max(jnp.abs(out - ref)) < 1e-5
