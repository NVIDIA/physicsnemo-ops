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

"""Regression tests for fixed bugs in the segment and sparse ops."""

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


@pytest.fixture
def x64():
    """Enable 64-bit JAX types for one test."""
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", False)


def test_jax_variance_of_values_with_a_large_mean(no_backend):
    values = (1000 + 0.01 * np.random.default_rng(0).standard_normal((100, 1))).astype(np.float32)
    offsets = np.array([0, 100])
    got = float(pj.segment_csr(jnp.asarray(values), jnp.asarray(offsets), reduce="var")[0, 0])
    want = float(values.astype(np.float64).var())
    assert got == pytest.approx(want, rel=1e-2)


@pytest.mark.parametrize("op", ["scatter", "sum", "mean"])
def test_jax_sums_of_16_bit_values_accumulate_in_float32(no_backend, op):
    ones = jnp.ones((1000, 1), jnp.bfloat16)
    t_ones = torch.ones(1000, 1, dtype=torch.bfloat16)
    if op == "scatter":
        got = pj.scatter(ones, jnp.zeros(1000, jnp.int32), 1)
        want = pt.scatter(t_ones, torch.zeros(1000, dtype=torch.int64), 1)
    else:
        got = pj.segment_csr(ones, jnp.array([0, 1000]), reduce=op)
        want = pt.segment_csr(t_ones, torch.tensor([0, 1000]), reduce=op)
    assert float(np.asarray(got, np.float32)[0, 0]) == float(want.float()[0, 0])


def test_jax_ordered_scatter_drops_out_of_range_indices(no_backend, deterministic):
    values = np.array([[1.0], [10.0], [100.0], [1000.0]], np.float32)
    index = np.array([0, 1, 5, 1], np.int32)
    got = pj.scatter(jnp.asarray(values), jnp.asarray(index), 3)
    want = pt.scatter(torch.from_numpy(values), torch.from_numpy(index), 3)
    assert want.ravel().tolist() == [1.0, 1010.0, 0.0]
    np.testing.assert_array_equal(np.asarray(got), want.numpy())


def test_jax_gather_csr_rejects_a_wrong_num_rows(no_backend):
    with pytest.raises((ValueError, RuntimeError)):
        pt.gather_csr(torch.tensor([[1.0], [2.0]]), torch.tensor([0, 2, 4]), 2)
    with pytest.raises(ValueError, match="num_rows"):
        pj.gather_csr(jnp.array([[1.0], [2.0]]), jnp.array([0, 2, 4]), 2)


def test_jax_csr_min_gradient_goes_to_the_lowest_index_on_ties(no_backend):
    values, offsets = np.array([[1.0], [1.0], [3.0], [2.0]], np.float32), np.array([0, 3, 3, 4])
    grad = jax.grad(lambda v: pj.segment_csr(v, jnp.asarray(offsets), reduce="min").sum())(
        jnp.asarray(values)
    )
    t_values = torch.from_numpy(values).requires_grad_(True)
    pt.segment_csr(t_values, torch.from_numpy(offsets), reduce="min").sum().backward()
    assert t_values.grad.ravel().tolist() == [1.0, 0.0, 0.0, 1.0]
    np.testing.assert_array_equal(np.asarray(grad), t_values.grad.numpy())


def test_torch_csr_min_backward_ignores_the_cotangent_of_an_empty_segment(no_backend):
    values = torch.tensor([[1.0], [2.0], [3.0]], requires_grad=True)
    out = pt.segment_csr(values, torch.tensor([0, 2, 2, 3]), reduce="min")
    out.backward(torch.tensor([[1.0], [float("nan")], [1.0]]))
    assert values.grad.ravel().tolist() == [1.0, 0.0, 1.0]


def test_jax_index_plan_arrays_share_one_dtype_with_x64(no_backend, x64):
    plan = pj.index_plan(jnp.asarray(np.array([2, 0, 1, 0], np.int64)), 3)
    assert plan.perm.dtype == plan.offsets.dtype == jnp.int64
