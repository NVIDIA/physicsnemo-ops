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


"""The FLARE reference function against the same math written in plain torch:
values, gradients, torch.compile."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from physicsnemo_ops.torch.attention.flare_attention import flare_attention  # noqa: E402

pytestmark = pytest.mark.torch

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]
NAMES = ("queries", "keys", "values")
sdpa = torch.nn.functional.scaled_dot_product_attention


def plain(queries, keys, values, scale=None):
    """The same two steps with torch functions only (FLARE, Puri et al. 2025)."""
    queries = queries.expand(keys.shape[0], -1, -1, -1)
    keys, values = keys.transpose(1, 2), values.transpose(1, 2)  # B H N D
    pooled = sdpa(queries, keys, values, scale=scale)
    return sdpa(keys, queries, pooled, scale=scale).transpose(1, 2)


def make(device, dtype=torch.float32, n=500, seed=0):
    """Shared queries (leading 1) and the keys and values of 2 clouds."""
    gen = torch.Generator().manual_seed(seed)
    shapes = ((1, 4, 8, 16), (2, n, 4, 16), (2, n, 4, 16))
    return tuple(
        torch.randn(shape, generator=gen).to(device=device, dtype=dtype).requires_grad_(True)
        for shape in shapes
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("scale", [None, 1.0])
def test_matches_plain_torch(device, dtype, scale):
    inputs = make(device, dtype)
    out = flare_attention(*inputs, scale=scale, precision="ieee")
    want = plain(*inputs, scale=scale)
    assert out.shape == want.shape and out.dtype == dtype
    torch.testing.assert_close(out, want, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_gradients_match_plain_torch(device):
    inputs = make(device, torch.float64)
    got = torch.autograd.grad(flare_attention(*inputs, precision="ieee").square().sum(), inputs)
    want = torch.autograd.grad(plain(*inputs).square().sum(), inputs)
    for name, g, w in zip(NAMES, got, want, strict=True):
        # Relative to the largest entry: the ops keep some float32 intermediates.
        assert (g - w).abs().max() <= 1e-5 * w.abs().max(), name


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_default_precision_on_gpu(dtype):
    """Default precision and 16-bit inputs: close to the float32 plain result."""
    inputs = make("cuda", n=4000)
    want = plain(*inputs)
    out = flare_attention(*(t.detach().to(dtype) for t in inputs)).float()
    tol = 5e-2 if dtype is torch.bfloat16 else 5e-3
    assert (out - want).abs().max() <= tol * want.abs().max()


@pytest.mark.parametrize("device", DEVICES)
def test_compiled_matches_eager(device):
    inputs = make(device)
    torch._dynamo.reset()

    def fn(queries, keys, values):
        return flare_attention(queries, keys, values, precision="ieee")

    eager = fn(*inputs)
    compiled = torch.compile(fn, fullgraph=True)(*inputs)
    torch.testing.assert_close(compiled, eager, rtol=1e-5, atol=1e-6)
    for g, w in zip(
        torch.autograd.grad(compiled.sum(), inputs),
        torch.autograd.grad(eager.sum(), inputs),
        strict=True,
    ):
        assert (g - w).abs().max() <= 1e-4 * w.abs().max()  # float32 sums in another order
