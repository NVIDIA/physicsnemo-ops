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

"""JAX frontend tests for sdf: jit parity with the torch path, grads, vmap,
and the native fallback."""

from __future__ import annotations

import numpy as np
import pytest

from support import sdf_meshes as meshes

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from physicsnemo_ops import _backend
from physicsnemo_ops.jax import sdf_build, sdf_query, signed_distance_field

gpu = pytest.mark.skipif(
    jax.default_backend() not in ("gpu", "cuda"), reason="requires a CUDA jax backend"
)


def _sphere(n=2000, seed=0, rings=20, segments=40):
    v, f = meshes.uv_sphere(rings, segments)
    rng = np.random.default_rng(seed)
    q = (rng.random((n, 3)) * 3 - 1.5).astype(np.float32)
    return jnp.asarray(v), jnp.asarray(f), jnp.asarray(q)


# The backend path returns int64 faces regardless of x64; the native jnp path cannot.
_FACE_DTYPE = jnp.int64 if _backend.enabled() else jax.dtypes.canonicalize_dtype(jnp.int64)


def _assert_same(a, b):
    """Bitwise on the backend; XLA may compile the native math differently."""
    if _backend.enabled():
        assert bool(jnp.array_equal(a, b))
    else:
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-6)


@gpu
@pytest.mark.gpu
@pytest.mark.jax
@pytest.mark.parametrize("sign", ["pseudo_normal", "winding_number"])
def test_jit_matches_analytic_sphere(sign):
    v, f, q = _sphere(rings=40, segments=80)
    sdf, _cp, face = jax.jit(lambda a, b, p: signed_distance_field(a, b, p, sign=sign))(v, f, q)
    r = jnp.linalg.norm(q, axis=-1)
    assert float(jnp.max(jnp.abs(sdf - (r - 1)))) < 5e-3
    away = jnp.abs(r - 1) > 0.02
    assert bool(jnp.all((sdf < 0)[away] == (r < 1)[away]))
    assert face.dtype == _FACE_DTYPE


@gpu
@pytest.mark.gpu
@pytest.mark.jax
def test_tetrahedron_values():
    v, f = meshes.tetrahedron()
    q = jnp.array([[1.0, 1.0, 1.0], [0.05, 0.1, 0.1]], jnp.float32)
    sdf, _cp, face = signed_distance_field(jnp.asarray(v), jnp.asarray(f), q)
    np.testing.assert_allclose(np.asarray(sdf), [1.1547, -0.05], atol=1e-4)
    assert np.asarray(face).tolist() == [3, 2]


@gpu
@pytest.mark.gpu
@pytest.mark.jax
def test_build_once_query_many_under_jit():
    v, f, q = _sphere()
    st = jax.jit(sdf_build)(v, f)
    a = jax.jit(lambda s, p: sdf_query(s, p)[0])(st, q)
    b = sdf_query(st, q)[0]
    _assert_same(a, b)


@gpu
@pytest.mark.gpu
@pytest.mark.jax
def test_grad_matches_finite_differences():
    v, f, q = _sphere(n=500, seed=3)
    st = sdf_build(v, f)

    def loss(p):
        sdf, cp, _ = sdf_query(st, p)
        return sdf, cp.sum(-1)

    def scalar(p):
        s, c = loss(p)
        return jnp.sum(s + c)

    g = jax.grad(scalar)(q)
    eps = 1e-3
    _, _, face0, feat0 = sdf_query(st, q, return_feature=True)
    stable = jnp.ones(q.shape[0], bool)
    fd = jnp.zeros_like(q)
    for d in range(3):
        e = jnp.zeros(3).at[d].set(eps)
        sp, cp_ = loss(q + e)
        sm, cm = loss(q - e)
        _, _, fap, fep = sdf_query(st, q + e, return_feature=True)
        _, _, fam, fem = sdf_query(st, q - e, return_feature=True)
        stable &= (fep == feat0) & (fem == feat0) & (fap == face0) & (fam == face0)
        fd = fd.at[:, d].set(((sp + cp_) - (sm + cm)) / (2 * eps))
    err = jnp.max(jnp.abs(g - fd), axis=-1)
    assert float(jnp.max(err[stable])) < 2e-2


@gpu
@pytest.mark.gpu
@pytest.mark.jax
def test_vmap_matches_loop():
    v, f, q = _sphere(n=60)
    st = sdf_build(v, f)
    batched = q.reshape(3, 20, 3)
    out = jax.vmap(lambda p: sdf_query(st, p)[0])(batched)
    ref = jnp.stack([sdf_query(st, p)[0] for p in batched])
    _assert_same(out, ref)


@pytest.mark.jax
def test_native_fallback_matches_oracle(monkeypatch):
    """The native jnp path matches the oracle, misses included."""
    import physicsnemo_ops.jax.sdf as mod

    monkeypatch.setattr(mod, "use_cuda_path", lambda *a: False)
    v, f = meshes.tetrahedron()
    q = np.array([[1.0, 1.0, 1.0], [0.05, 0.1, 0.1], [3.0, 3.0, 3.0]], np.float32)
    sdf, _cp, face = signed_distance_field(
        jnp.asarray(v), jnp.asarray(f), jnp.asarray(q), max_dist=2.0
    )
    ref = meshes.sdf_reference(v, f, q, max_dist=2.0)
    np.testing.assert_allclose(np.asarray(sdf)[:2], ref[0][:2], atol=1e-5)
    assert np.isnan(np.asarray(sdf)[2]) and int(np.asarray(face)[2]) == -1
    assert np.asarray(face)[:2].tolist() == ref[2][:2].tolist()


@pytest.mark.jax
def test_rejects_bad_arguments():
    v, f = meshes.tetrahedron()
    with pytest.raises(ValueError):
        sdf_build(jnp.asarray(v)[:, :2], jnp.asarray(f))
    st = (
        sdf_build(jnp.asarray(v), jnp.asarray(f))
        if jax.default_backend() not in ("gpu", "cuda")
        else None
    )
    if st is not None:
        with pytest.raises(ValueError):
            sdf_query(st, jnp.zeros((4, 3)), sign="closest")


@gpu
@pytest.mark.gpu
@pytest.mark.jax
def test_check_grads_and_misses_on_cuda_path():
    from jax.test_util import check_grads

    v, f, q = _sphere(n=200, seed=9)
    st = sdf_build(v, f)
    # Keep points off feature boundaries so the piecewise gradient is smooth.
    _sdf0, _, face0, feat0 = sdf_query(st, q, return_feature=True)
    eps = 1e-3
    stable = jnp.ones(q.shape[0], bool)
    for d in range(3):
        e = jnp.zeros(3).at[d].set(eps)
        for sgn in (-1.0, 1.0):
            _, _, fa, fe = sdf_query(st, q + sgn * e, return_feature=True)
            stable &= (fa == face0) & (fe == feat0)
    qs = q[stable][:64]
    check_grads(lambda p: sdf_query(st, p)[0], (qs,), order=1, modes=["rev"], atol=1e-2, rtol=1e-2)
    check_grads(lambda p: sdf_query(st, p)[1], (qs,), order=1, modes=["rev"], atol=1e-2, rtol=1e-2)
    # Misses on the CUDA path, and int64 faces even with x64 off.
    far = jnp.array([[5.0, 5.0, 5.0], [0.0, 0.0, 0.0]], jnp.float32)
    sdf, cp, face, feat = sdf_query(st, far, max_dist=1.5, return_feature=True)
    assert face.dtype == _FACE_DTYPE and feat.dtype == jnp.int32
    assert (
        bool(jnp.isnan(sdf[0]))
        and bool(jnp.isnan(cp[0]).all())
        and int(face[0]) == -1
        and int(feat[0]) == -1
    )
    assert bool(jnp.isfinite(sdf[1])) and int(face[1]) >= 0
    # Unbounded default never misses; grad through jit matches eager.
    g_eager = jax.grad(lambda p: jnp.sum(sdf_query(st, p)[0]))(qs)
    g_jit = jax.jit(jax.grad(lambda p: jnp.sum(sdf_query(st, p)[0])))(qs)
    assert bool(jnp.allclose(g_eager, g_jit, atol=1e-6))
