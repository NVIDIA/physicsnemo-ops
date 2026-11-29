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

"""JAX frontend tests for fused_mlp: jit parity, grads (backend backward and
composite fallback), check_grads, vmap."""

from __future__ import annotations

import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp
import numpy as np

from physicsnemo_ops.jax import fused_mlp
from physicsnemo_ops.jax.fused_mlp import _reference

gpu = pytest.mark.skipif(
    jax.default_backend() not in ("gpu", "cuda"), reason="requires a CUDA jax backend"
)
N = 2071


def _params(key, widths, dtype=jnp.float32):
    ws, bs = [], []
    for i in range(len(widths) - 1):
        key, k1, k2 = jax.random.split(key, 3)
        ws.append(
            (jax.random.normal(k1, (widths[i + 1], widths[i])) * 1.7 / widths[i] ** 0.5).astype(
                dtype
            )
        )
        bs.append((jax.random.normal(k2, (widths[i + 1],)) * 0.1).astype(dtype))
    return ws, bs


def _relerr(got, ref):
    got32 = jnp.asarray(got).astype(jnp.float32)
    ref32 = jnp.asarray(ref).astype(jnp.float32)
    return float(jnp.max(jnp.abs(got32 - ref32)) / (jnp.max(jnp.abs(ref32)) + 1e-9))


@gpu
@pytest.mark.gpu
@pytest.mark.parametrize("widths", [(64, 64, 64), (3, 128, 128, 9), (33, 61, 17)])
def test_jax_jit_matches_reference(widths):
    key = jax.random.PRNGKey(0)
    ws, bs = _params(key, widths)
    x = jax.random.normal(jax.random.PRNGKey(1), (N, widths[0]))
    y = jax.jit(lambda a, w, b: fused_mlp(a, w, b, activation="silu"))(x, ws, bs)
    ref = _reference(x, tuple(ws), tuple(bs), 3, 0.01, False)
    assert float(jnp.max(jnp.abs(y - ref)) / jnp.max(jnp.abs(ref))) < 2e-3


@gpu
@pytest.mark.gpu
@pytest.mark.parametrize("widths", [(64, 64, 64), (24, 128, 128, 40)])
def test_jax_grad_bf16_matches_reference(widths):
    key = jax.random.PRNGKey(2)
    ws, bs = _params(key, widths, jnp.bfloat16)
    x = jax.random.normal(jax.random.PRNGKey(3), (N, widths[0])).astype(jnp.bfloat16)

    def loss(a, w, b):
        return jnp.sum(fused_mlp(a, w, b, activation="silu").astype(jnp.float32))

    def loss_ref(a, w, b):
        return jnp.sum(
            _reference(
                a.astype(jnp.float32),
                tuple(t.astype(jnp.float32) for t in w),
                tuple(t.astype(jnp.float32) for t in b),
                3,
                0.01,
                False,
            )
        )

    grads = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(x, ws, bs)
    refs = jax.grad(loss_ref, argnums=(0, 1, 2))(x, ws, bs)
    for g, r in zip(jax.tree.leaves(grads), jax.tree.leaves(refs), strict=True):
        assert (
            float(jnp.max(jnp.abs(g.astype(jnp.float32) - r)) / (jnp.max(jnp.abs(r)) + 1e-9)) < 3e-2
        )


@gpu
@pytest.mark.gpu
def test_jax_composite_region_first_and_second_order():
    """A bf16 shape whose forward runs on the backend while its VJP is composite: grads
    and reverse-over-reverse match the analytic fp32 reference (finite differences are
    meaningless on a bf16 forward, so both sides are analytic)."""
    from physicsnemo_ops import _backend
    from physicsnemo_ops.jax.fused_mlp import _JAX_DTYPE_CODE
    from physicsnemo_ops.ops.fused_mlp import backend_serves

    if not _backend.enabled():
        pytest.skip("needs the backend: the test is about its forward with a composite VJP")
    widths = (256, 256)
    code = _JAX_DTYPE_CODE[jnp.dtype(jnp.bfloat16)]
    assert backend_serves(code, list(widths), False) and not backend_serves(
        code, list(widths), True
    )
    ws, bs = _params(jax.random.PRNGKey(4), widths, jnp.bfloat16)
    x = jax.random.normal(jax.random.PRNGKey(5), (64, widths[0])).astype(jnp.bfloat16)
    v = jax.random.normal(jax.random.PRNGKey(6), (64, widths[0]))
    ws32 = tuple(t.astype(jnp.float32) for t in ws)
    bs32 = tuple(t.astype(jnp.float32) for t in bs)

    def loss(a):
        return jnp.sum(jnp.tanh(fused_mlp(a.astype(jnp.bfloat16), ws, bs, activation="tanh")))

    def loss_ref(a):
        return jnp.sum(jnp.tanh(_reference(a, ws32, bs32, 7, 0.01, False)))

    x32 = x.astype(jnp.float32)
    g, g_ref = jax.grad(loss)(x32), jax.grad(loss_ref)(x32)
    assert float(jnp.max(jnp.abs(g - g_ref)) / jnp.max(jnp.abs(g_ref))) < 5e-2
    hv = jax.grad(lambda a: jnp.vdot(jax.grad(loss)(a), v))(x32)
    hv_ref = jax.grad(lambda a: jnp.vdot(jax.grad(loss_ref)(a), v))(x32)
    assert float(jnp.max(jnp.abs(hv - hv_ref)) / jnp.max(jnp.abs(hv_ref))) < 1e-1


@gpu
@pytest.mark.gpu
def test_jax_vmap_matches_loop():
    widths = (16, 32, 8)
    ws, bs = _params(jax.random.PRNGKey(6), widths)
    xs = jax.random.normal(jax.random.PRNGKey(7), (4, 300, widths[0]))
    f = lambda a: fused_mlp(a, ws, bs, activation="relu")
    out = jax.vmap(f)(xs)
    ref = jnp.stack([f(a) for a in xs])
    np.testing.assert_array_equal(np.asarray(out), np.asarray(ref))


@gpu
@pytest.mark.gpu
def test_jax_composite_knob_rev_over_rev(monkeypatch):
    """The composite-backward setting makes a backend-served shape double-differentiable."""
    monkeypatch.setenv("PNO_FUSED_MLP_BWD", "composite")
    widths = (64, 64)
    ws, bs = _params(jax.random.PRNGKey(8), widths)
    x = jax.random.normal(jax.random.PRNGKey(9), (64, widths[0]))
    v = jax.random.normal(jax.random.PRNGKey(10), (64, widths[0]))

    def loss(a):
        return jnp.sum(jnp.tanh(fused_mlp(a, ws, bs, activation="tanh")))

    def loss_ref(a):
        return jnp.sum(jnp.tanh(_reference(a, tuple(ws), tuple(bs), 7, 0.01, False)))

    hv = jax.grad(lambda a: jnp.vdot(jax.grad(loss)(a), v))(x)
    hv_ref = jax.grad(lambda a: jnp.vdot(jax.grad(loss_ref)(a), v))(x)
    assert float(jnp.max(jnp.abs(hv - hv_ref)) / jnp.max(jnp.abs(hv_ref))) < 2e-2


def test_jax_rejects_bad_chain():
    x = jnp.zeros((8, 16), jnp.float32)
    with pytest.raises(ValueError):
        fused_mlp(x, [jnp.zeros((32, 16)), jnp.zeros((8, 24))], None)


@gpu
@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16, jnp.float16])
def test_jax_grad_no_bias_last_activation(dtype):
    """bias=None (None cotangents), last_activation, all three dtypes; grads vs the
    analytic fp32 reference."""
    widths = (24, 64, 40)
    ws, _ = _params(jax.random.PRNGKey(11), widths, dtype)
    x = jax.random.normal(jax.random.PRNGKey(12), (N, widths[0])).astype(dtype)
    ws32 = tuple(t.astype(jnp.float32) for t in ws)

    def loss(a, w):
        y = fused_mlp(a, w, None, activation="gelu_tanh", last_activation=True)
        return jnp.sum(y.astype(jnp.float32))

    def loss_ref(a, w):
        return jnp.sum(_reference(a.astype(jnp.float32), w, (None, None), 4, 0.01, True))

    gx, gw = jax.jit(jax.grad(loss, argnums=(0, 1)))(x, ws)
    rx, rw = jax.grad(loss_ref, argnums=(0, 1))(x, ws32)
    tol = 5e-3 if dtype == jnp.float32 else 3e-2
    assert _relerr(gx, rx) < tol
    assert all(_relerr(g, r) < tol for g, r in zip(gw, rw, strict=True))
    assert all(g.dtype == w.dtype for g, w in zip(gw, ws, strict=True))


@gpu
@pytest.mark.gpu
def test_jax_grad_fp32_wide_hidden():
    """fp32 (TF32) backward with 128-wide hidden layers."""
    widths = (24, 128, 128, 40)
    ws, bs = _params(jax.random.PRNGKey(13), widths)
    x = jax.random.normal(jax.random.PRNGKey(14), (N, widths[0]))

    def loss(a, w, b):
        return jnp.sum(fused_mlp(a, w, b, activation="silu"))

    def loss_ref(a, w, b):
        return jnp.sum(_reference(a, w, b, 3, 0.01, False))

    grads = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(x, ws, bs)
    refs = jax.grad(loss_ref, argnums=(0, 1, 2))(x, tuple(ws), tuple(bs))
    for g, r in zip(jax.tree.leaves(grads), jax.tree.leaves(refs), strict=True):
        assert _relerr(g, r) < 5e-3


@gpu
@pytest.mark.gpu
def test_jax_exact_route_matches_finite_differences(monkeypatch):
    """PNO_FUSED_MLP_ROUTE=exact: exact fp32 numerics, so check_grads holds."""
    monkeypatch.setenv("PNO_FUSED_MLP_ROUTE", "exact")
    widths = (16, 32, 8)
    ws, bs = _params(jax.random.PRNGKey(15), widths)
    x = jax.random.normal(jax.random.PRNGKey(16), (128, widths[0]))
    from jax.test_util import check_grads

    f = lambda a, w, b: fused_mlp(a, w, b, activation="tanh")
    check_grads(f, (x, ws, bs), order=1, modes=["rev"], atol=1e-2, rtol=1e-2)


@gpu
@pytest.mark.gpu
def test_jax_exact_route_is_not_tf32(monkeypatch):
    """The exact route must change the numerics relative to the tf32 default."""
    widths = (32, 64, 32)
    ws, bs = _params(jax.random.PRNGKey(17), widths)
    x = jax.random.normal(jax.random.PRNGKey(18), (N, widths[0]))
    ref64 = (
        np.asarray(
            _reference(
                jnp.asarray(np.asarray(x, np.float64)),
                tuple(jnp.asarray(np.asarray(w, np.float64)) for w in ws),
                tuple(jnp.asarray(np.asarray(b, np.float64)) for b in bs),
                3,
                0.01,
                False,
                strict=True,
            )
        )
        if jax.config.jax_enable_x64
        else None
    )
    monkeypatch.setenv("PNO_FUSED_MLP_ROUTE", "exact")
    y_exact = fused_mlp(x, ws, bs)
    monkeypatch.delenv("PNO_FUSED_MLP_ROUTE")
    y_tf32 = fused_mlp(x, ws, bs)
    assert not np.array_equal(np.asarray(y_exact), np.asarray(y_tf32))
    if ref64 is not None:
        assert _relerr(y_exact, ref64) < 1e-5


@gpu
@pytest.mark.gpu
def test_jax_empty_rows_forward_and_grad():
    widths = (16, 32, 8)
    ws, bs = _params(jax.random.PRNGKey(19), widths)
    x = jnp.zeros((0, 16), jnp.float32)
    y = jax.jit(lambda a, w, b: fused_mlp(a, w, b))(x, ws, bs)
    assert y.shape == (0, 8)
    gw = jax.grad(lambda w: jnp.sum(fused_mlp(x, w, bs)))(ws)
    assert all(g.shape == w.shape and not bool(jnp.any(g)) for g, w in zip(gw, ws, strict=True))


@gpu
@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
@pytest.mark.parametrize("activation", ["silu", "gelu_tanh"])
def test_jax_grad_no_bias_16bit_three_layers(dtype, activation):
    """biases=None with 16-bit dtypes and three layers, for two activations; grads vs
    the analytic fp32 reference."""
    widths = (24, 64, 40, 64)
    ws, _ = _params(jax.random.PRNGKey(21), widths, dtype)
    x = jax.random.normal(jax.random.PRNGKey(22), (N, widths[0])).astype(dtype)
    ws32 = tuple(t.astype(jnp.float32) for t in ws)
    code = 3 if activation == "silu" else 4

    def loss(a, w):
        return jnp.sum(fused_mlp(a, w, None, activation=activation).astype(jnp.float32))

    def loss_ref(a, w):
        return jnp.sum(_reference(a.astype(jnp.float32), w, (None,) * 3, code, 0.01, False))

    gx, gw = jax.jit(jax.grad(loss, argnums=(0, 1)))(x, ws)
    rx, rw = jax.grad(loss_ref, argnums=(0, 1))(x, ws32)
    assert _relerr(gx, rx) < 3e-2
    assert all(_relerr(g, r) < 3e-2 for g, r in zip(gw, rw, strict=True))
