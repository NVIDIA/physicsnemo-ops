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

"""unique_rows / lookup_rows on the JAX frontend: np.unique parity on the
valid prefix, jit, lookup hits and misses, and the native fallback."""

from __future__ import annotations

import numpy as np
import pytest


def np_reference(rows):
    """np.unique(axis=0) with inverse and counts (always sorted)."""
    return np.unique(rows, axis=0, return_inverse=True, return_counts=True)


def make_rows(n, c, bound, dtype=np.int64, seed=3):
    return np.random.default_rng(seed).integers(0, bound, (n, c)).astype(dtype)


@pytest.mark.gpu
@pytest.mark.jax
class TestJax:
    def test_valid_prefix_parity(self):
        import jax.numpy as jnp

        from physicsnemo_ops.jax import unique_rows

        rows_np = make_rows(50_000, 2, 500)
        ru, _ri, rc = np_reference(rows_np)
        u, inv, cnt, nu = unique_rows(
            jnp.asarray(rows_np), 500, return_inverse=True, return_counts=True
        )
        k = int(nu)
        assert nu.shape == ()
        # trim=True (outside jit) cuts to the exact size.
        tu, tc = unique_rows(jnp.asarray(rows_np), 500, return_counts=True, trim=True)
        np.testing.assert_array_equal(np.asarray(tu), ru)
        np.testing.assert_array_equal(np.asarray(tc), rc)
        assert k == ru.shape[0]
        np.testing.assert_array_equal(np.asarray(u)[:k], ru)
        np.testing.assert_array_equal(np.asarray(u)[np.asarray(inv)], rows_np)
        np.testing.assert_array_equal(np.asarray(cnt)[:k], rc)
        assert (np.asarray(u)[k:] == 0).all()

    def test_jit(self):
        import jax.numpy as jnp

        import jax
        from physicsnemo_ops.jax import unique_rows

        rows_np = make_rows(10_000, 2, 100)
        with pytest.raises(ValueError, match="trim=True"):
            jax.jit(lambda r: unique_rows(r, 100, trim=True))(jnp.asarray(rows_np))
        fn = jax.jit(lambda r: unique_rows(r, 100)[0])
        np.testing.assert_array_equal(
            np.asarray(fn(jnp.asarray(rows_np)))[: np.unique(rows_np, axis=0).shape[0]],
            np.unique(rows_np, axis=0),
        )

    def test_lookup(self):
        import jax.numpy as jnp

        from physicsnemo_ops.jax import lookup_rows

        ref_np = np.unique(make_rows(20_000, 2, 800), axis=0)
        qry_np = make_rows(4_000, 2, 900, seed=11)
        idx = np.asarray(lookup_rows(jnp.asarray(ref_np), jnp.asarray(qry_np), 800))
        ref_set = {tuple(r) for r in ref_np.tolist()}
        for q, i in zip(qry_np.tolist(), idx.tolist(), strict=True):
            if i >= 0:
                assert ref_np[i].tolist() == q
            else:
                assert tuple(q) not in ref_set or max(q) >= 800

    def test_native_fallback_parity(self):
        import sys

        import jax.numpy as jnp

        from physicsnemo_ops.jax import lookup_rows, unique_rows

        rows_np = make_rows(5_000, 2, 60)
        ref_np = np.unique(rows_np, axis=0)
        cuda_u = unique_rows(jnp.asarray(rows_np), 60, return_inverse=True, return_counts=True)
        cuda_idx = lookup_rows(jnp.asarray(ref_np), jnp.asarray(rows_np), 60)
        mod = sys.modules["physicsnemo_ops.jax.unique_rows"]
        orig = mod.use_cuda_path
        mod.use_cuda_path = lambda *a: False
        try:
            fb_u = unique_rows(jnp.asarray(rows_np), 60, return_inverse=True, return_counts=True)
            fb_idx = lookup_rows(jnp.asarray(ref_np), jnp.asarray(rows_np), 60)
        finally:
            mod.use_cuda_path = orig
        for a, b in zip(cuda_u, fb_u, strict=True):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        np.testing.assert_array_equal(np.asarray(cuda_idx), np.asarray(fb_idx))
