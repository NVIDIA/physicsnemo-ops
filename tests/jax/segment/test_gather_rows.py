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

"""JAX ``index_plan`` / ``gather_rows`` / the deterministic ``scatter`` sum against numpy
and the torch frontend: values, jit, gradients, plan reuse."""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402

from physicsnemo_ops.jax import IndexPlan, gather_rows, index_plan, scatter  # noqa: E402

pytestmark = [pytest.mark.jax, pytest.mark.usefixtures("deterministic")]

M, E = 37, 400


def data(seed=0):
    rng = np.random.default_rng(seed)
    index = rng.integers(0, M, E).astype(np.int32)
    index[index == 5] = 6  # a row nothing points to
    return (
        rng.standard_normal((M, 3)).astype(np.float32),
        index,
        rng.standard_normal((E, 3)).astype(np.float32),
    )


def test_plan_matches_torch():
    torch = pytest.importorskip("torch")
    from physicsnemo_ops import torch as pno_torch

    _, index, _ = data()
    plan = index_plan(jnp.asarray(index), M)
    want = pno_torch.index_plan(torch.from_numpy(index), M)
    assert isinstance(plan, IndexPlan) and type(plan) is type(want)
    np.testing.assert_array_equal(np.asarray(plan.perm), want.perm.numpy())
    np.testing.assert_array_equal(np.asarray(plan.offsets), want.offsets.numpy())


def test_values_jit_and_plan_reuse():
    rows, index, updates = data()
    want_scatter = np.zeros((M, 3), np.float32)
    np.add.at(want_scatter, index, updates)
    j_index = jnp.asarray(index)
    plan = index_plan(j_index, M)
    for p in (None, plan):
        np.testing.assert_array_equal(np.asarray(gather_rows(rows, j_index, p)), rows[index])
        np.testing.assert_allclose(
            np.asarray(scatter(updates, j_index, M, plan=p)), want_scatter, rtol=1e-5, atol=1e-5
        )
    got = jax.jit(lambda v, i: scatter(v, i, M))(jnp.asarray(updates), j_index)
    np.testing.assert_allclose(np.asarray(got), want_scatter, rtol=1e-5, atol=1e-5)
    assert not np.asarray(got)[5].any()  # empty row
    got = jax.jit(lambda v, i: gather_rows(v, i))(jnp.asarray(rows), j_index)
    np.testing.assert_array_equal(np.asarray(got), rows[index])


def test_each_is_the_gradient_of_the_other():
    rows, index, updates = data()
    j_index = jnp.asarray(index)
    weights = jnp.asarray(updates)
    grad = jax.jit(jax.grad(lambda v: (gather_rows(v, j_index) * weights).sum()))(jnp.asarray(rows))
    want = np.zeros((M, 3), np.float32)
    np.add.at(want, index, updates)
    np.testing.assert_allclose(np.asarray(grad), want, rtol=1e-5, atol=1e-5)
    row_weights = jnp.asarray(rows)
    grad = jax.grad(lambda v: (scatter(v, j_index, M) * row_weights).sum())(weights)
    np.testing.assert_allclose(np.asarray(grad), rows[index], rtol=1e-6, atol=1e-6)


def test_validation():
    rows, index, _ = data()
    with pytest.raises(TypeError, match="int32/int64"):
        index_plan(jnp.asarray(index, dtype=jnp.float32), M)
    with pytest.raises(ValueError, match="different number of rows"):
        gather_rows(jnp.asarray(rows), jnp.asarray(index), index_plan(jnp.asarray(index), M + 1))
