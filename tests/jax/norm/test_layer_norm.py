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

"""JAX layer / RMS norm vs the torch oracle, under jit and grad."""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
torch = pytest.importorskip("torch")

import jax.numpy as jnp

from physicsnemo_ops.jax import layer_norm, rms_norm

pytestmark = pytest.mark.jax


@pytest.mark.parametrize("rms", [False, True])
def test_matches_torch_with_residual(rms):
    rng = np.random.default_rng(0)
    x, r = rng.standard_normal((2, 2, 40, 24), dtype=np.float32)
    w, b = rng.standard_normal((2, 24), dtype=np.float32)
    if rms:
        out, h = jax.jit(lambda *a: rms_norm(a[0], a[1], residual=a[2], return_residual=True))(
            x, w, r
        )
        ref = torch.nn.functional.rms_norm(
            torch.from_numpy(x + r), (24,), torch.from_numpy(w), eps=1e-5
        )
    else:
        out, h = jax.jit(
            lambda *a: layer_norm(a[0], a[1], a[2], residual=a[3], return_residual=True)
        )(x, w, b, r)
        ref = torch.nn.functional.layer_norm(
            torch.from_numpy(x + r), (24,), torch.from_numpy(w), torch.from_numpy(b)
        )
    np.testing.assert_allclose(np.asarray(out), ref.numpy(), atol=2e-5, rtol=2e-5)
    np.testing.assert_array_equal(np.asarray(h), x + r)


def test_grad_matches_torch():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((30, 16))
    w, b = rng.standard_normal((2, 16))
    gx, gw = jax.grad(lambda a, ww: jnp.sum(jnp.tanh(layer_norm(a, ww, jnp.asarray(b)))), (0, 1))(
        jnp.asarray(x, jnp.float32), jnp.asarray(w, jnp.float32)
    )
    tx, tw = (torch.tensor(t, dtype=torch.float64, requires_grad=True) for t in (x, w))
    torch.tanh(torch.nn.functional.layer_norm(tx, (16,), tw, torch.tensor(b))).sum().backward()
    np.testing.assert_allclose(np.asarray(gx), tx.grad.numpy(), atol=1e-4)
    np.testing.assert_allclose(np.asarray(gw), tw.grad.numpy(), atol=1e-4)
