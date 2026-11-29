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

"""JAX on a CPU-only platform: the ops import, run on the native fallbacks
and differentiate. Deliberately not gpu-marked."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.torch


def test_jax_cpu_fallback_subprocess():
    """JAX_PLATFORMS=cpu in a subprocess: import works with no CUDA plugin
    active, ops lower to the native fallbacks, grads flow."""
    import os
    import subprocess
    import sys

    pytest.importorskip("jax")
    code = (
        "import numpy as np\n"
        "import jax, jax.numpy as jnp\n"
        "from physicsnemo_ops.jax import scatter\n"
        "assert jax.default_backend() == 'cpu'\n"
        "rng = np.random.default_rng(0)\n"
        "data = jnp.asarray(rng.standard_normal((500, 3)), dtype=jnp.float32)\n"
        "ids = jnp.asarray(rng.integers(0, 16, 500), dtype=jnp.int32)\n"
        "out = jax.jit(lambda d, i: scatter(d, i, 16))(data, ids)\n"
        "ref = np.zeros((16, 3), np.float32)\n"
        "np.add.at(ref, np.asarray(ids), np.asarray(data))\n"
        "np.testing.assert_allclose(np.asarray(out), ref, rtol=1e-5, atol=1e-5)\n"
        "g = jax.grad(lambda d: scatter(d, ids, 16).sum())(data)\n"
        "np.testing.assert_allclose(np.asarray(g), np.ones_like(ref[ids]))\n"
        "mx = scatter(data, ids, 16, reduce='max')\n"
        "assert np.asarray(mx).shape == (16, 3)\n"
        "print('ok')\n"
    )
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout
