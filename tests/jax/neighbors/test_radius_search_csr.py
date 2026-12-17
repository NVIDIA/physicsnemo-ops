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

"""radius_search_csr on the JAX frontend."""

from __future__ import annotations

import numpy as np
import pytest

from support.radius_ref import assert_csr_matches_reference


@pytest.mark.gpu
@pytest.mark.jax
class TestRadiusSearchCsrJax:
    @pytest.mark.parametrize("batched", [False, True])
    def test_matches_reference(self, batched):
        import jax.numpy as jnp

        from physicsnemo_ops.jax import radius_search_csr

        rng = np.random.default_rng(31 if batched else 32)
        pts = rng.random((2, 600, 3) if batched else (800, 3), dtype=np.float32)
        qry = rng.random((2, 80, 3) if batched else (120, 3), dtype=np.float32)
        idx, off = radius_search_csr(jnp.asarray(pts), jnp.asarray(qry), 0.2)
        assert_csr_matches_reference(pts, qry, np.asarray(idx), np.asarray(off), 0.2)

    def test_two_dimensions(self):
        import jax.numpy as jnp

        from physicsnemo_ops.jax import radius_search_csr

        rng = np.random.default_rng(33)
        pts = rng.random((500, 2), dtype=np.float32)
        qry = rng.random((70, 2), dtype=np.float32)
        idx, off = radius_search_csr(jnp.asarray(pts), jnp.asarray(qry), 0.1)
        assert_csr_matches_reference(pts, qry, np.asarray(idx), np.asarray(off), 0.1)

    def test_empty(self):
        import jax.numpy as jnp

        from physicsnemo_ops.jax import radius_search_csr

        idx, off = radius_search_csr(
            jnp.zeros((0, 3), jnp.float32), jnp.zeros((5, 3), jnp.float32), 0.5
        )
        assert idx.shape == (0,) and np.asarray(off).tolist() == [0, 0, 0, 0, 0, 0]
