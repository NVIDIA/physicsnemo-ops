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

"""farthest_point_sampling on the JAX frontend: exact parity vs the oracle,
jit and vmap, batched clouds, and argument errors."""

from __future__ import annotations

import numpy as np
import pytest

from support import oracles


@pytest.mark.gpu
@pytest.mark.jax
class TestFarthestPointSamplingJax:
    @pytest.mark.parametrize(
        ("shape", "k"), [((500, 3), 500), ((2, 3, 400, 2), 60), ((3000, 5), 200)]
    )
    def test_matches_oracle_and_jit(self, shape, k):
        import jax.numpy as jnp

        import jax
        from physicsnemo_ops.jax import farthest_point_sampling

        pts = np.random.default_rng(k).random(shape, dtype=np.float32)
        start = np.random.default_rng(k + 1).integers(0, shape[-2], shape[:-2], dtype=np.int32)
        ref = oracles.farthest_point_sampling(pts, k, start)
        out = farthest_point_sampling(jnp.asarray(pts), k, jnp.asarray(start))
        assert out.dtype == jnp.int32
        np.testing.assert_array_equal(np.asarray(out), ref)
        jitted = jax.jit(lambda p, s: farthest_point_sampling(p, k, s))
        np.testing.assert_array_equal(np.asarray(jitted(jnp.asarray(pts), jnp.asarray(start))), ref)

    def test_known_answer_and_repeats(self):
        import jax.numpy as jnp

        from physicsnemo_ops.jax import farthest_point_sampling

        line = np.zeros((9, 3), np.float32)
        line[:, 0] = np.arange(9)
        assert np.asarray(farthest_point_sampling(jnp.asarray(line), 3)).tolist() == [0, 8, 4]
        pairs = jnp.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [1.0, 0.0]], dtype=jnp.float32)
        assert np.asarray(farthest_point_sampling(pairs, 4)).tolist() == [0, 1, 0, 0]

    def test_vmap(self):
        import jax.numpy as jnp

        import jax
        from physicsnemo_ops.jax import farthest_point_sampling

        pts = np.random.default_rng(1).random((4, 300, 3), dtype=np.float32)
        out = jax.vmap(lambda p: farthest_point_sampling(p, 25))(jnp.asarray(pts))
        np.testing.assert_array_equal(np.asarray(out), oracles.farthest_point_sampling(pts, 25))

    def test_errors(self):
        import jax.numpy as jnp

        from physicsnemo_ops.jax import farthest_point_sampling

        pts = jnp.zeros((10, 3), jnp.float32)
        with pytest.raises(ValueError, match="num_samples"):
            farthest_point_sampling(pts, 11)
        with pytest.raises(TypeError, match="float32"):
            farthest_point_sampling(pts.astype(jnp.float16), 2)
