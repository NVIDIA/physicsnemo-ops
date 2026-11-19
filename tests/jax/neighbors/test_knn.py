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

"""knn on the JAX frontend: exact parity vs the oracle, jit and vmap, batched
clouds, dtype rejection, and the native fallback."""

from __future__ import annotations

import numpy as np
import pytest

from support.oracles import assert_knn_exact as check_exact


def surface(rng, n):
    """Car-like superellipsoid shell."""
    v = rng.standard_normal((n, 3)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
    half = np.array([2.0, 0.8, 0.6], dtype=np.float32)
    r = np.sum(np.abs(v / half) ** 4, axis=1, keepdims=True) ** -0.25
    return (v * r).astype(np.float32)


LAYOUTS = {
    "uniform": lambda rng, n: rng.random((n, 3), dtype=np.float32),
    "surface": surface,
    "negative": lambda rng, n: (rng.random((n, 3)) * 20 - 10).astype(np.float32),
    "clustered": lambda rng, n: np.concatenate(
        [rng.standard_normal((n // 2, 3)) * 0.01, rng.standard_normal((n - n // 2, 3)) * 10]
    ).astype(np.float32),
}


def make_case(layout, n=20_000, q=5_000, seed=3):
    rng = np.random.default_rng(seed)
    return LAYOUTS[layout](rng, n), LAYOUTS[layout](rng, q)


@pytest.mark.gpu
@pytest.mark.jax
class TestKnnJax:
    def test_exact_and_jit(self):
        import jax.numpy as jnp

        import jax
        from physicsnemo_ops.jax import knn

        pts_np, qry_np = make_case("surface")
        idx, d2 = knn(jnp.asarray(pts_np), jnp.asarray(qry_np), 8)
        check_exact(pts_np, qry_np, np.asarray(idx), np.asarray(d2), 8)
        jf = jax.jit(lambda p, q: knn(p, q, 8)[1])
        np.testing.assert_allclose(
            np.asarray(jf(jnp.asarray(pts_np), jnp.asarray(qry_np))), np.asarray(d2)
        )

    def test_rejects_non_float32(self):
        """16-bit clouds are rejected with a TypeError."""
        import jax.numpy as jnp

        from physicsnemo_ops.jax import knn

        pts_np, qry_np = make_case("uniform", n=200, q=50)
        for dt in (jnp.float16, jnp.bfloat16):
            with pytest.raises(TypeError, match="float32"):
                knn(jnp.asarray(pts_np, dt), jnp.asarray(qry_np, dt), 4)

    def test_native_fallback_parity(self):
        import sys

        import jax.numpy as jnp

        from physicsnemo_ops.jax import knn

        pts_np, qry_np = make_case("uniform", n=2_000, q=500)
        cuda_idx, cuda_d = knn(jnp.asarray(pts_np), jnp.asarray(qry_np), 8)
        mod = sys.modules["physicsnemo_ops.jax.knn"]
        orig = mod.use_cuda_path
        mod.use_cuda_path = lambda *a: False
        try:
            fb_idx, fb_d = knn(jnp.asarray(pts_np), jnp.asarray(qry_np), 8)
        finally:
            mod.use_cuda_path = orig
        np.testing.assert_array_equal(np.asarray(cuda_idx), np.asarray(fb_idx))
        np.testing.assert_allclose(np.asarray(cuda_d), np.asarray(fb_d), rtol=1e-5, atol=1e-6)

    def test_batched_matches_per_cloud(self):
        """[B, N, 3] inputs are batched; rows equal per-cloud calls."""
        import jax.numpy as jnp

        import jax
        from physicsnemo_ops.jax import knn

        rng = np.random.default_rng(4)
        pts_np = np.stack([LAYOUTS[lay](rng, 2_500) for lay in ("uniform", "surface")])
        qry_np = np.stack([LAYOUTS[lay](rng, 600) for lay in ("uniform", "surface")])
        pts, qry = jnp.asarray(pts_np), jnp.asarray(qry_np)
        idx, d2 = jax.jit(lambda p, q: knn(p, q, 8))(pts, qry)
        assert idx.shape == (2, 600, 8)
        for b in range(2):
            ref_idx, ref_d2 = knn(pts[b], qry[b], 8)
            np.testing.assert_array_equal(np.asarray(idx[b]), np.asarray(ref_idx))
            np.testing.assert_array_equal(np.asarray(d2[b]), np.asarray(ref_d2))
            check_exact(pts_np[b], qry_np[b], np.asarray(idx[b]), np.asarray(d2[b]), 8)
        # vmap over the leading dim gives the same rows.
        v_idx, v_d2 = jax.vmap(lambda p, q: knn(p, q, 8))(pts, qry)
        np.testing.assert_array_equal(np.asarray(v_idx), np.asarray(idx))
        np.testing.assert_array_equal(np.asarray(v_d2), np.asarray(d2))
