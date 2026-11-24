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

"""Regression tests for fixed bugs in kNN and radius search."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def no_backend(monkeypatch):
    """Run the frontends' own implementations (the bugs below are in those)."""
    monkeypatch.setenv("PNO_IMPL", "-backend")


jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

import physicsnemo_ops.jax as pj  # noqa: E402
import physicsnemo_ops.torch as pt  # noqa: E402

pytestmark = [pytest.mark.jax, pytest.mark.torch]


@pytest.mark.parametrize(("n", "q"), [(0, 4), (5, 0)])
def test_jax_knn_with_no_points_or_no_queries(no_backend, n, q):
    idx, dist = pj.knn(jnp.zeros((2, n, 3)), jnp.zeros((2, q, 3)), 2)
    t_idx, t_dist = pt.knn(torch.zeros(2, n, 3), torch.zeros(2, q, 3), 2)
    np.testing.assert_array_equal(np.asarray(idx), t_idx.numpy())
    np.testing.assert_array_equal(np.asarray(dist), t_dist.numpy())


def test_jax_knn_never_returns_non_finite_points(no_backend):
    points = np.array([[0, 0, 0], [np.nan, 0, 0], [1, 0, 0], [np.inf, 0, 0]], np.float32)
    query = np.zeros((1, 3), np.float32)
    idx, _ = pj.knn(jnp.asarray(points), jnp.asarray(query), 4)
    t_idx, _ = pt.knn(torch.from_numpy(points), torch.from_numpy(query), 4)
    np.testing.assert_array_equal(np.asarray(idx), t_idx.numpy())  # [[0, 2, -1, -1]]


def test_jax_radius_includes_a_point_exactly_on_the_radius(no_backend):
    points = np.array([[np.float32(0.1), 0, 0]], np.float32)
    query = np.zeros((1, 3), np.float32)
    _, counts = pj.radius_search(jnp.asarray(points), jnp.asarray(query), 0.1, 4)
    _, t_counts = pt.radius_search(torch.from_numpy(points), torch.from_numpy(query), 0.1, 4)
    assert t_counts.tolist() == [1]
    assert np.asarray(counts).tolist() == [1]


def test_jax_radius_fallback_samples_a_saturated_query(no_backend):
    points = np.random.default_rng(0).uniform(-0.1, 0.1, (50, 3)).astype(np.float32)
    query = np.zeros((1, 3), np.float32)
    idx, counts = pj.radius_search(jnp.asarray(points), jnp.asarray(query), 1.0, 4)
    assert np.asarray(counts).tolist() == [4]
    assert np.asarray(idx)[0].tolist() != [0, 1, 2, 3]


def test_jax_radius_accepts_a_numpy_float_radius(no_backend):
    points = np.zeros((3, 3), np.float32)
    _, counts = pj.radius_search(jnp.asarray(points), jnp.asarray(points), np.float32(0.5), 4)
    assert np.asarray(counts).tolist() == [3, 3, 3]
