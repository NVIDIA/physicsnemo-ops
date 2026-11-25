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

"""JAX transform coverage: check_grads (order 2, reverse), jit parity,
grad-under-jit, vmap."""

from __future__ import annotations

import numpy as np
import pytest

from support.oracles import segment_sum as segment_sum_reference

pytestmark = [pytest.mark.gpu, pytest.mark.jax]

jax = pytest.importorskip("jax")

N, C, SEGMENTS = 64, 4, 9


@pytest.fixture
def inputs():
    rng = np.random.default_rng(11)
    import jax.numpy as jnp

    data = jnp.asarray(rng.standard_normal((N, C)), dtype=jnp.float32)
    ids = jnp.asarray(rng.integers(0, SEGMENTS, N), dtype=jnp.int32)
    return data, ids


def test_forward_matches_reference(inputs):
    from physicsnemo_ops.jax import scatter

    data, ids = inputs
    expected = segment_sum_reference(np.asarray(data), np.asarray(ids), SEGMENTS)
    out = scatter(data, ids, SEGMENTS)
    np.testing.assert_allclose(np.asarray(out), expected, rtol=1e-5, atol=1e-6)


def test_jit_parity(inputs):
    from functools import partial

    from physicsnemo_ops.jax import scatter

    data, ids = inputs
    jitted = jax.jit(partial(scatter, num_rows=SEGMENTS))
    np.testing.assert_allclose(
        np.asarray(jitted(data, ids)),
        np.asarray(scatter(data, ids, SEGMENTS)),
        rtol=1e-6,
        atol=1e-6,
    )


def test_check_grads_reverse_order2(inputs):
    from jax.test_util import check_grads

    from physicsnemo_ops.jax import scatter

    data, ids = inputs
    data = data.astype(jax.numpy.float64) if jax.config.jax_enable_x64 else data

    check_grads(
        lambda x: scatter(x, ids, SEGMENTS),
        (data,),
        order=2,
        modes=["rev"],
        atol=1e-2,
        rtol=1e-2,
    )


def test_grad_is_gather(inputs):
    import jax.numpy as jnp

    from physicsnemo_ops.jax import scatter

    data, ids = inputs
    g = jax.grad(lambda x: (scatter(x, ids, SEGMENTS) ** 2).sum())(data)
    out = scatter(data, ids, SEGMENTS)
    expected = (2 * out)[ids]
    np.testing.assert_allclose(np.asarray(g), np.asarray(expected), rtol=1e-5, atol=1e-5)
    assert isinstance(g, jnp.ndarray)


def test_grad_under_jit(inputs):
    from physicsnemo_ops.jax import scatter

    data, ids = inputs

    @jax.jit
    def loss_grad(x):
        return jax.grad(lambda y: scatter(y, ids, SEGMENTS).sum())(x)

    g = loss_grad(data)
    # d(sum of segment sums)/d(data) == 1 everywhere
    np.testing.assert_allclose(np.asarray(g), np.ones_like(np.asarray(data)))


def test_vmap_matches_loop(inputs):
    import jax.numpy as jnp

    from physicsnemo_ops.jax import scatter

    data, ids = inputs
    batch = jnp.stack([data, data * 2, data - 1])

    batched = jax.vmap(lambda x: scatter(x, ids, SEGMENTS))(batch)
    looped = jnp.stack([scatter(b, ids, SEGMENTS) for b in batch])
    np.testing.assert_allclose(np.asarray(batched), np.asarray(looped), rtol=1e-6)
