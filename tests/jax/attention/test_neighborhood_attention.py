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

"""JAX frontend tests for attn_na2d: jit, grad, vmap, FFI and native paths."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from physicsnemo_ops import _backend
from physicsnemo_ops._core.dispatch import IMPL_ENV
from physicsnemo_ops.jax import attn_na2d

gpu = pytest.mark.skipif(
    jax.default_backend() not in ("gpu", "cuda"), reason="requires a CUDA jax backend"
)

# (B, H, W, heads, D, kernel_h, kernel_w)
CASES = [(1, 13, 17, 2, 32, 5, 7), (2, 9, 10, 1, 48, 9, 3)]
TOL = {"tf32": 1e-2, "tf32x3": 2e-5, "ieee": 2e-5}


@pytest.fixture(params=["backend", "native"])
def path(request, monkeypatch):
    """Run on the FFI kernels (when installed) or the jnp implementation."""
    if request.param == "backend":
        if not _backend.enabled():
            pytest.skip("backend not installed")
    else:
        monkeypatch.setenv(IMPL_ENV, "-backend")
    return request.param


def _starts(n, k):
    return np.clip(np.arange(n) - k // 2, 0, n - k)


def reference(q, k, v, kh, kw):
    """float64 numpy neighborhood attention via a dense window mask."""
    q, k, v = (np.asarray(t, dtype=np.float64) for t in (q, k, v))
    b, h, w, heads, d = q.shape
    ys, xs = _starts(h, kh), _starts(w, kw)
    yy, xx = np.repeat(np.arange(h), w), np.tile(np.arange(w), h)
    row = (yy[None] >= ys[yy][:, None]) & (yy[None] < ys[yy][:, None] + kh)
    col = (xx[None] >= xs[xx][:, None]) & (xx[None] < xs[xx][:, None] + kw)
    qf, kf, vf = (t.reshape(b, h * w, heads, d).transpose(0, 2, 1, 3) for t in (q, k, v))
    logits = np.where(row & col, qf @ kf.transpose(0, 1, 3, 2) * d**-0.5, -np.inf)
    p = np.exp(logits - logits.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    return (p @ vf).transpose(0, 2, 1, 3).reshape(b, h, w, heads, d)


def _dense(q, k, v, kh, kw):
    """The same masked-dense math in jnp at HIGHEST precision (for gradients)."""
    b, h, w, heads, d = q.shape
    ys, xs = _starts(h, kh), _starts(w, kw)
    yy, xx = np.repeat(np.arange(h), w), np.tile(np.arange(w), h)
    mask = ((yy[None] >= ys[yy][:, None]) & (yy[None] < ys[yy][:, None] + kh)) & (
        (xx[None] >= xs[xx][:, None]) & (xx[None] < xs[xx][:, None] + kw)
    )
    qf, kf, vf = (t.reshape(b, h * w, heads, d) for t in (q, k, v))
    hi = jax.lax.Precision.HIGHEST
    logits = jnp.einsum("bihd,bjhd->bhij", qf, kf, precision=hi) * d**-0.5
    p = jax.nn.softmax(jnp.where(mask, logits, -jnp.inf), axis=-1)
    return jnp.einsum("bhij,bjhd->bihd", p, vf, precision=hi).reshape(q.shape)


def _inputs(case, seed=0, dtype=jnp.float32):
    keys = jax.random.split(jax.random.PRNGKey(seed), 3)
    return [jax.random.normal(kk, case[:5], dtype=jnp.float32).astype(dtype) for kk in keys]


def _rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return np.abs(a - b).max() / np.abs(b).max()


@gpu
@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["tf32", "tf32x3", "ieee"])
@pytest.mark.parametrize("case", CASES, ids=lambda c: "x".join(map(str, c)))
def test_jit_forward_and_grad(case, precision, path):
    kh, kw = case[5:]
    q, k, v = _inputs(case)
    fn = jax.jit(lambda a, b, c: attn_na2d(a, b, c, (kh, kw), precision=precision))
    assert _rel(fn(q, k, v), reference(q, k, v, kh, kw)) < TOL[precision]

    def loss(f):
        return lambda a, b, c: jnp.sum(jnp.tanh(f(a, b, c)))

    got = jax.jit(jax.grad(loss(fn), argnums=(0, 1, 2)))(q, k, v)
    want = jax.grad(loss(lambda a, b, c: _dense(a, b, c, kh, kw)), argnums=(0, 1, 2))(q, k, v)
    for g, r in zip(got, want, strict=True):
        assert _rel(g, r) < TOL[precision]


@gpu
@pytest.mark.gpu
def test_backend_lowers_to_ffi(path, monkeypatch):
    if path != "backend":
        pytest.skip("FFI path only")
    case = CASES[0]
    q, k, v = _inputs(case)
    hlo = jax.jit(lambda a, b, c: attn_na2d(a, b, c, 5)).lower(q, k, v).as_text()
    assert "pno_attn_na2d_fwd" in hlo
    monkeypatch.setattr(_backend.module(), "attn_na2d_serves", lambda *a, **kw: False)
    hlo = jax.jit(lambda a, b, c: attn_na2d(a, b, c, 5)).lower(q, k, v).as_text()
    assert "pno_attn_na2d_fwd" not in hlo


@gpu
@pytest.mark.gpu
def test_bf16(path):
    case = CASES[0]
    kh, kw = case[5:]
    q, k, v = _inputs(case, dtype=jnp.bfloat16)
    out = jax.jit(lambda a, b, c: attn_na2d(a, b, c, (kh, kw)))(q, k, v)
    assert out.dtype == jnp.bfloat16
    assert _rel(out, reference(q, k, v, kh, kw)) < 1.5e-2


@gpu
@pytest.mark.gpu
def test_vmap_matches_loop(path):
    case = (2, 9, 11, 2, 16, 3, 5)
    keys = jax.random.split(jax.random.PRNGKey(3), 3)
    q, k, v = (jax.random.normal(kk, (3, *case[:5]), dtype=jnp.float32) for kk in keys)
    fn = lambda a, b, c: attn_na2d(a, b, c, case[5:], precision="tf32x3")
    batched = jax.vmap(fn)(q, k, v)
    looped = jnp.stack([fn(q[i], k[i], v[i]) for i in range(3)])
    assert _rel(batched, looped) < 1e-6


def test_native_second_derivative(monkeypatch):
    """The jnp path's VJP is JAX's own, so higher orders are exact."""
    monkeypatch.setenv(IMPL_ENV, "-backend")
    case = (1, 5, 6, 1, 4, 3, 3)
    q, k, v = _inputs(case)

    def f(fn):
        return lambda a: jnp.sum(jax.grad(lambda x: jnp.sum(jnp.sin(fn(x, k, v))))(a) ** 2)

    got = jax.grad(f(lambda a, b, c: attn_na2d(a, b, c, 3, precision="ieee")))(q)
    want = jax.grad(f(lambda a, b, c: _dense(a, b, c, 3, 3)))(q)
    assert _rel(got, want) < 1e-4


def test_native_deterministic_mode(monkeypatch, deterministic):
    """Deterministic mode: the jnp backward repeats bitwise and matches the default."""
    import physicsnemo_ops

    monkeypatch.setenv(IMPL_ENV, "-backend")
    case = CASES[1]
    q, k, v = _inputs(case)

    def grads():
        loss = lambda a, b, c: jnp.sum(jnp.sin(attn_na2d(a, b, c, case[5:], precision="ieee")))
        return jax.grad(loss, argnums=(0, 1, 2))(q, k, v)

    fixed = [grads(), grads()]
    for a, b in zip(*fixed, strict=True):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    physicsnemo_ops.use_deterministic_algorithms(False)
    for a, b in zip(fixed[0], grads(), strict=True):
        assert _rel(a, b) < 1e-5


def test_rejects():
    q, k, v = _inputs(CASES[0])
    with pytest.raises(ValueError):
        attn_na2d(q, k, v, 4)
    with pytest.raises(ValueError):
        attn_na2d(q, k, v, (3, 19))
    with pytest.raises(ValueError):
        attn_na2d(q, k[:, :3], v, 3)
    with pytest.raises(TypeError):
        attn_na2d(q, k.astype(jnp.bfloat16), v, 3)
