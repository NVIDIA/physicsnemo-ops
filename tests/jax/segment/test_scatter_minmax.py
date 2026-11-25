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

"""segment_min / segment_max on the JAX frontend: init= composition and jit
vs the numpy oracle."""

from __future__ import annotations

import numpy as np
import pytest

from support.oracles import segment_reduce as reference

pytestmark = pytest.mark.gpu

N, C, SEGMENTS = 200, 3, 16  # SEGMENTS chosen so some segments are empty


def make_case(dtype, seed=5):
    rng = np.random.default_rng(seed)
    if np.issubdtype(np.dtype(dtype), np.integer):
        data = rng.integers(-1000, 1000, size=(N, C)).astype(dtype)
    else:
        data = (rng.standard_normal((N, C)) * 100).astype(dtype)
    # ids drawn from [0, SEGMENTS-4): the last few segments stay empty
    ids = rng.integers(0, SEGMENTS - 4, N).astype(np.int64)
    return data, ids


@pytest.mark.jax
def test_jax_init_composition():
    import jax.numpy as jnp

    from physicsnemo_ops.jax import scatter

    data, ids = make_case(np.float32)
    base = np.random.default_rng(10).standard_normal((SEGMENTS, C)).astype(np.float32) * 100
    out = scatter(jnp.asarray(data), jnp.asarray(ids), SEGMENTS, jnp.asarray(base), reduce="max")
    np.testing.assert_array_equal(np.asarray(out), reference("max", data, ids, SEGMENTS, init=base))


@pytest.mark.jax
def test_jax_jit_works():
    from functools import partial

    import jax.numpy as jnp

    import jax
    from physicsnemo_ops.jax import scatter

    data, ids = make_case(np.float32)
    jitted = jax.jit(partial(scatter, num_rows=SEGMENTS, reduce="min"))
    out = jitted(jnp.asarray(data), jnp.asarray(ids))
    np.testing.assert_array_equal(np.asarray(out), reference("min", data, ids, SEGMENTS))
