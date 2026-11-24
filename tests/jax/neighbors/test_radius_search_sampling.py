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

"""Sampling contract of radius_search when more than K points qualify.

When K binds, the K returned indices must be a pseudo-random sample of the
qualifying points rather than a spatially one-sided subset. The test pins
the mean distance a uniform sample of a ball must have.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")


@pytest.mark.gpu
@pytest.mark.jax
@pytest.mark.parametrize("sample", ["points", "volume"])
def test_jax_saturated_sample_is_unbiased(sample: str) -> None:
    """The spread statistic must hold on the JAX frontend too, in both modes."""
    import jax.numpy as jnp
    import numpy as np

    import jax
    from physicsnemo_ops.jax import radius_search

    rng = np.random.default_rng(6)
    points = jnp.asarray(rng.random((200_000, 3), dtype=np.float32))
    queries = jnp.asarray((0.2 + 0.6 * rng.random((512, 3))).astype(np.float32))
    radius, max_neighbors = 0.1, 32
    indices, counts = jax.jit(
        lambda p, q: radius_search(p, q, radius, max_neighbors, sample=sample)
    )(points, queries)
    counts = np.asarray(counts)
    assert np.all(counts == max_neighbors)
    nb = np.asarray(points)[np.asarray(indices)] - np.asarray(queries)[:, None, :]
    assert abs((np.linalg.norm(nb, axis=-1) / radius).mean() - 0.75) < 0.05
