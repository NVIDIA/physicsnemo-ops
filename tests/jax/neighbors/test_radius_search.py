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

"""JAX eager, jit, and vmap tests for radius_search."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.jax


def _assert_result(indices: np.ndarray, counts: np.ndarray, max_neighbors: int) -> None:
    first_count = min(3, max_neighbors)
    assert counts.tolist() == [first_count, 1]
    first_indices = indices[0, :first_count].tolist()
    assert len(first_indices) == len(set(first_indices))
    if max_neighbors >= 3:
        assert set(first_indices) == {0, 1, 2}
    else:
        assert set(first_indices).issubset({0, 1, 2})
    assert indices[1, 0] == 3
    assert np.all(indices[0, first_count:] == 0)
    assert np.all(indices[1, 1:] == 0)


@pytest.mark.parametrize("max_neighbors", [2, 4])
def test_radius_search_jax_eager_and_jit(max_neighbors: int) -> None:
    import jax.numpy as jnp

    import jax
    from physicsnemo_ops.jax import radius_search

    points = jnp.asarray(
        [[-0.5, 0.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [2.0, 0.0, 0.0]],
        dtype=jnp.float32,
    )
    queries = jnp.asarray([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=jnp.float32)

    eager = radius_search(points, queries, 0.5, max_neighbors)
    compiled = jax.jit(lambda p, q: radius_search(p, q, 0.5, max_neighbors))(points, queries)
    _assert_result(np.asarray(eager[0]), np.asarray(eager[1]), max_neighbors)
    np.testing.assert_array_equal(
        np.sort(np.asarray(eager[0]), axis=-1),
        np.sort(np.asarray(compiled[0]), axis=-1),
    )
    np.testing.assert_array_equal(np.asarray(eager[1]), np.asarray(compiled[1]))


def test_radius_search_jax_jit_large_cloud() -> None:
    """A larger cloud under jit: every query matches the brute-force reference."""
    import jax.numpy as jnp

    import jax
    from physicsnemo_ops.jax import radius_search

    rng = np.random.default_rng(0)
    points_np = rng.random((20000, 3), dtype=np.float32)
    queries_np = rng.random((64, 3), dtype=np.float32)
    radius, max_neighbors = 0.1, 8

    compiled = jax.jit(lambda p, q: radius_search(p, q, radius, max_neighbors))
    indices, counts = compiled(jnp.asarray(points_np), jnp.asarray(queries_np))
    indices = np.asarray(indices)
    counts = np.asarray(counts)
    assert indices.shape == (64, max_neighbors)
    assert counts.shape == (64,)

    d2 = np.sum(
        (points_np[None].astype(np.float64) - queries_np[:, None].astype(np.float64)) ** 2,
        axis=-1,
    )
    for qi in range(64):
        expected = set(np.flatnonzero(d2[qi] <= radius * radius).tolist())
        n = int(counts[qi])
        assert n == min(len(expected), max_neighbors)
        got = indices[qi, :n].tolist()
        assert len(set(got)) == n
        if len(expected) <= max_neighbors:
            assert set(got) == expected
        else:
            assert set(got) <= expected
        assert np.all(indices[qi, n:] == 0)


def test_radius_search_jax_vmap() -> None:
    import jax.numpy as jnp

    import jax
    from physicsnemo_ops.jax import radius_search

    points = jnp.asarray(
        [
            [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [2.0, 0.0, 0.0]],
            [[10.0, 0.0, 0.0], [10.5, 0.0, 0.0], [12.0, 0.0, 0.0]],
        ],
        dtype=jnp.float32,
    )
    queries = points[:, :1]
    mapped = jax.vmap(lambda p, q: radius_search(p, q, 0.5, 3))(points, queries)
    indices = np.asarray(mapped[0])
    counts = np.asarray(mapped[1])
    assert counts.tolist() == [[2], [2]]
    for batch_index in range(2):
        assert set(indices[batch_index, 0, :2].tolist()) == {0, 1}
        assert np.all(indices[batch_index, 0, 2:] == 0)


def test_cpu_committed_arrays_use_fallback():
    """Arrays committed to a CPU device must route to the jnp fallback even
    when the default backend is CUDA."""
    import jax.numpy as jnp

    import jax
    from physicsnemo_ops.jax import radius_search

    cpu = jax.devices("cpu")[0]
    pts = jax.device_put(jnp.zeros((4, 3), dtype=jnp.float32), cpu)
    _idx, cnt = radius_search(pts, pts, radius=0.5, max_neighbors=2)
    assert cnt.shape == (4,)
    assert int(cnt[0]) == 2  # coincident points saturate at K
