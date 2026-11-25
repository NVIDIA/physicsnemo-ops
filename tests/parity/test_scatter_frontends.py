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


"""torch and JAX agree on ``scatter`` / ``segment_csr``, values and gradients (CPU)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

import physicsnemo_ops  # noqa: E402
import physicsnemo_ops.jax as pj  # noqa: E402
import physicsnemo_ops.torch as pt  # noqa: E402

# Ties (rows 1 and 2 of the first column), and an output row without entries.
VALUES = np.array([[1.0, 5.0], [3.0, 2.0], [3.0, 7.0], [0.0, 0.5]], np.float32)
INDEX = np.array([0, 2, 2, 0], np.int32)


@pytest.fixture(params=[False, True], ids=["fast", "deterministic"])
def mode(request):
    before = physicsnemo_ops.are_deterministic_algorithms_enabled()
    physicsnemo_ops.use_deterministic_algorithms(request.param)
    yield
    physicsnemo_ops.use_deterministic_algorithms(before)


@pytest.mark.parametrize("reduce", ["sum", "mean", "min", "max"])
def test_scatter_values_and_gradients(mode, reduce):
    values = torch.from_numpy(VALUES).requires_grad_(True)
    index = torch.from_numpy(INDEX)
    out = pt.scatter(values, index, 3, reduce=reduce)
    (grad,) = torch.autograd.grad(out.sum(), values)
    assert out[1].tolist() == [0.0, 0.0]  # no entries
    if reduce in ("min", "max"):  # the lowest index wins a tie
        assert grad[:, 0].tolist() == ([0, 1, 0, 1] if reduce == "min" else [1, 1, 0, 0])
    j_index = jnp.asarray(INDEX)
    j_out = pj.scatter(jnp.asarray(VALUES), j_index, 3, reduce=reduce)
    j_grad = jax.grad(lambda v: pj.scatter(v, j_index, 3, reduce=reduce).sum())(jnp.asarray(VALUES))
    np.testing.assert_allclose(np.asarray(j_out), out.detach().numpy(), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(j_grad), grad.numpy(), rtol=1e-6)


@pytest.mark.parametrize("reduce", ["sum", "min", "max"])
def test_scatter_init_starts_the_reduction(mode, reduce):
    init = np.full((3, 2), 2.0, np.float32)
    out = pt.scatter(
        torch.from_numpy(VALUES), torch.from_numpy(INDEX), 3, torch.from_numpy(init), reduce=reduce
    )
    j_out = pj.scatter(jnp.asarray(VALUES), jnp.asarray(INDEX), 3, jnp.asarray(init), reduce=reduce)
    assert out[1].tolist() == [2.0, 2.0]  # a row without entries keeps init
    want = {"sum": [3.0, 7.5], "min": [0.0, 0.5], "max": [2.0, 5.0]}[reduce]
    assert out[0].tolist() == want
    np.testing.assert_allclose(np.asarray(j_out), out.numpy(), rtol=1e-6)


def test_scatter_matches_segment_csr_on_sorted_rows(mode):
    order = np.argsort(INDEX, kind="stable")
    offsets = np.searchsorted(INDEX[order], np.arange(4)).astype(np.int64)
    for reduce in ("sum", "mean", "min", "max"):
        by_index = pt.scatter(torch.from_numpy(VALUES), torch.from_numpy(INDEX), 3, reduce=reduce)
        by_offsets = pt.segment_csr(
            torch.from_numpy(VALUES[order]), torch.from_numpy(offsets), reduce=reduce
        )
        torch.testing.assert_close(by_index, by_offsets)


def test_options_that_do_not_apply_are_rejected():
    values, index = torch.from_numpy(VALUES), torch.from_numpy(INDEX)
    offsets = torch.tensor([0, 2, 4])
    with pytest.raises(ValueError, match="reduce"):
        pt.scatter(values, index, 3, reduce="prod")
    with pytest.raises(ValueError, match="init"):
        pt.scatter(values, index, 3, torch.zeros(3, 2), reduce="mean")
    with pytest.raises(ValueError, match="ddof"):
        pt.segment_csr(values, offsets, reduce="sum", ddof=1)
    with pytest.raises(ValueError, match="return_indices"):
        pt.segment_csr(values, offsets, reduce="mean", return_indices=True)
