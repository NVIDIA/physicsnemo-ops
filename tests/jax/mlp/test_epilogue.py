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

"""JAX ``epilogue`` and the epilogue arguments of ``fused_mlp`` against the
torch frontend."""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
torch = pytest.importorskip("torch")

import jax.numpy as jnp  # noqa: E402

import physicsnemo_ops.jax as pj  # noqa: E402
import physicsnemo_ops.torch as pt  # noqa: E402

pytestmark = [pytest.mark.jax, pytest.mark.torch]


def rand(*shape, seed=0):
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


@pytest.mark.parametrize("activation", ["identity", "silu", "leaky_relu"])
def test_epilogue_matches_torch(activation):
    y, bias, residual = rand(5, 7, 16), rand(16, seed=1), rand(5, 7, 16, seed=2)
    kwargs = {"activation": activation, "scale": 0.5, "negative_slope": 0.2}
    got = jax.jit(lambda a, b, r: pj.epilogue(a, bias=b, residual=r, **kwargs))(y, bias, residual)
    want = pt.epilogue(
        torch.from_numpy(y),
        bias=torch.from_numpy(bias),
        residual=torch.from_numpy(residual),
        **kwargs,
    )
    np.testing.assert_allclose(np.asarray(got), want.numpy(), rtol=1e-5, atol=1e-6)
    half = pj.epilogue(jnp.asarray(y), scale=2.0, out_dtype=jnp.float16)
    assert half.dtype == jnp.float16
    np.testing.assert_allclose(np.asarray(half, dtype=np.float32), 2.0 * y, rtol=2e-3, atol=2e-3)
    grad = jax.grad(lambda a: pj.epilogue(a, bias=jnp.asarray(bias), **kwargs).sum())(
        jnp.asarray(y)
    )
    assert bool(jnp.isfinite(grad).all())


def test_fused_mlp_epilogue_arguments_match_torch():
    x, residual = rand(40, 16), rand(40, 8, seed=1)
    weights = [rand(32, 16, seed=2) * 0.2, rand(8, 32, seed=3) * 0.2]
    biases = [rand(32, seed=4) * 0.1, None]
    got = pj.fused_mlp(
        jnp.asarray(x),
        [jnp.asarray(w) for w in weights],
        [None if b is None else jnp.asarray(b) for b in biases],
        activation="relu",
        allow_tf32=False,
        scale=0.5,
        residual=jnp.asarray(residual),
    )
    want = pt.fused_mlp(
        torch.from_numpy(x),
        [torch.from_numpy(w) for w in weights],
        [None if b is None else torch.from_numpy(b) for b in biases],
        activation="relu",
        allow_tf32=False,
        scale=0.5,
        residual=torch.from_numpy(residual),
    )
    np.testing.assert_allclose(np.asarray(got), want.numpy(), rtol=1e-5, atol=1e-5)
