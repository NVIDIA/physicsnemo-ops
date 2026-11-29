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

"""Frontend-agnostic numerics for fused_mlp against a numpy float64
reference: torch (CUDA + CPU), generic cuda (CuPy), jax. Covers degenerate
and ragged shapes (N=0, N=1, N=17, odd widths)."""

from __future__ import annotations

import numpy as np
import pytest

from physicsnemo_ops.ops.fused_mlp import Activation

ACT_NP = {
    Activation.IDENTITY: lambda z: z,
    Activation.RELU: lambda z: np.maximum(z, 0),
    Activation.LEAKY_RELU: lambda z: np.where(z > 0, z, 0.01 * z),
    Activation.SILU: lambda z: z / (1 + np.exp(-z)),
    Activation.GELU_TANH: lambda z: (
        0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z**3)))
    ),
    Activation.GELU_ERF: lambda z: 0.5 * z * (1 + _erf(z / np.sqrt(2))),
    Activation.SIGMOID: lambda z: 1 / (1 + np.exp(-z)),
    Activation.TANH: np.tanh,
}


def _erf(x):
    from math import erf

    return np.vectorize(erf, otypes=[np.float64])(x)


def reference(x, ws, bs, act, last_act):
    h = x.astype(np.float64)
    for l, (w, b) in enumerate(zip(ws, bs, strict=True)):
        h = h @ w.astype(np.float64).T
        if b is not None:
            h = h + b.astype(np.float64)
        if l < len(ws) - 1 or last_act:
            h = ACT_NP[act](h)
    return h


def make(n, widths, seed=0, bias=True):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, widths[0])).astype(np.float32)
    ws = [
        (rng.standard_normal((widths[i + 1], widths[i])) * 1.7 / np.sqrt(widths[i])).astype(
            np.float32
        )
        for i in range(len(widths) - 1)
    ]
    bs = [
        (rng.standard_normal(widths[i + 1]) * 0.1).astype(np.float32) if bias else None
        for i in range(len(widths) - 1)
    ]
    return x, ws, bs


def relerr(got, ref):
    scale = np.abs(ref).max() if ref.size else 1.0
    return np.abs(got.astype(np.float64) - ref).max() / max(scale, 1e-30) if ref.size else 0.0


SHAPES = [
    (0, (16, 32)),
    (1, (3, 5, 2)),
    (17, (33, 61, 17)),
    (4103, (64, 64, 64, 64)),
    (1000, (7, 128, 128, 9)),
]


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("n,widths", SHAPES)
@pytest.mark.parametrize("act", list(Activation))
def test_torch_cuda_numerics(n, widths, act):
    import torch
    from physicsnemo_ops.torch import fused_mlp

    x, ws, bs = make(n, widths)
    y = fused_mlp(
        torch.from_numpy(x).cuda(),
        [torch.from_numpy(w).cuda() for w in ws],
        [torch.from_numpy(b).cuda() for b in bs],
        activation=act,
        last_activation=True,
    )
    assert relerr(y.cpu().numpy(), reference(x, ws, bs, act, True)) < 5e-3  # tf32 class


@pytest.mark.torch
@pytest.mark.parametrize("n,widths", SHAPES)
def test_torch_cpu_numerics(n, widths):
    import torch
    from physicsnemo_ops.torch import fused_mlp

    x, ws, bs = make(n, widths, bias=False)
    y = fused_mlp(torch.from_numpy(x), [torch.from_numpy(w) for w in ws], None, activation="silu")
    assert relerr(y.numpy(), reference(x, ws, bs, Activation.SILU, False)) < 1e-5


@pytest.mark.gpu
@pytest.mark.cupy
@pytest.mark.parametrize("n,widths", SHAPES)
def test_cupy_numerics(n, widths):
    import cupy as cp

    from physicsnemo_ops.cuda import fused_mlp

    x, ws, bs = make(n, widths)
    y = fused_mlp(
        cp.asarray(x), [cp.asarray(w) for w in ws], [cp.asarray(b) for b in bs], activation="gelu"
    )
    assert relerr(cp.asnumpy(y), reference(x, ws, bs, Activation.GELU_ERF, False)) < 3e-3


@pytest.mark.gpu
@pytest.mark.jax
@pytest.mark.parametrize("n,widths", SHAPES)
def test_jax_numerics(n, widths):
    import jax.numpy as jnp

    import jax

    if jax.default_backend() not in ("gpu", "cuda"):
        pytest.skip("requires a CUDA jax backend")
    from physicsnemo_ops.jax import fused_mlp

    x, ws, bs = make(n, widths)
    y = jax.jit(lambda a, w, b: fused_mlp(a, w, b, activation="silu"))(
        jnp.asarray(x), [jnp.asarray(w) for w in ws], [jnp.asarray(b) for b in bs]
    )
    assert relerr(np.asarray(y), reference(x, ws, bs, Activation.SILU, False)) < 3e-3
