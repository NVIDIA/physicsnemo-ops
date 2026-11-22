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


"""The slice-attention reference function against the same math written in
plain torch: values, gradients, torch.compile."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from physicsnemo_ops.torch.attention.physics_attention import slice_attention  # noqa: E402

pytestmark = pytest.mark.torch

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]
NAMES = ("x_mid", "fx_mid", "slice_weight", "slice_bias", "inv_tau", "qkv_weight")
EPS = 1e-2


def plain(x_mid, fx_mid, slice_weight, slice_bias, inv_tau, qkv_weight):
    """The same three steps with torch functions only (Transolver, Wu et al. 2024)."""
    x_mid, fx_mid = x_mid.transpose(1, 2), fx_mid.transpose(1, 2)  # B H N D
    logits = (x_mid @ slice_weight.T + slice_bias) * inv_tau.reshape(1, -1, 1, 1)
    weights = torch.softmax(logits, dim=-1)  # B H N S
    tokens = torch.einsum("bhnd,bhns->bhsd", fx_mid, weights)
    tokens = tokens / (weights.sum(2)[..., None] + EPS)
    q, k, v = (tokens @ qkv_weight.T).chunk(3, dim=-1)
    tokens = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    return torch.einsum("bhsd,bhns->bhnd", tokens, weights).transpose(1, 2)


def make(device, dtype=torch.float32, n=500, seed=0):
    """Features of 2 clouds (4 heads of 16) and the parameters of 8 slices."""
    gen = torch.Generator().manual_seed(seed)
    shapes = ((2, n, 4, 16), (2, n, 4, 16), (8, 16), (8,), None, (48, 16))
    scales = (1.0, 1.0, 0.3, 0.1, None, 0.25)
    out = []
    for shape, scale in zip(shapes, scales, strict=True):
        if shape is None:  # unequal inverse temperatures
            value = torch.tensor([2.0, 1.4, 0.7, 0.2])
        else:
            value = torch.randn(shape, generator=gen) * scale
        out.append(value.to(device=device, dtype=dtype).requires_grad_(True))
    return tuple(out)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_matches_plain_torch(device, dtype):
    inputs = make(device, dtype)
    out, want = slice_attention(*inputs, precision="ieee"), plain(*inputs)
    assert out.shape == want.shape and out.dtype == dtype
    torch.testing.assert_close(out, want, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_gradients_match_plain_torch(device):
    inputs = make(device, torch.float64)
    got = torch.autograd.grad(slice_attention(*inputs, precision="ieee").square().sum(), inputs)
    want = torch.autograd.grad(plain(*inputs).square().sum(), inputs)
    for name, g, w in zip(NAMES, got, want, strict=True):
        # Relative to the largest entry: the ops keep some float32 intermediates.
        assert (g - w).abs().max() <= 1e-6 * w.abs().max(), name


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_default_precision_on_gpu(dtype):
    """Default precision and 16-bit inputs: close to the float32 plain result."""
    inputs = make("cuda", n=4000)
    want = plain(*inputs)
    out = slice_attention(*(t.detach().to(dtype) for t in inputs)).float()
    tol = 5e-2 if dtype is torch.bfloat16 else 5e-3
    assert (out - want).abs().max() <= tol * want.abs().max()


@pytest.mark.parametrize("device", DEVICES)
def test_compiled_matches_eager(device):
    inputs = make(device)
    torch._dynamo.reset()

    def fn(*args):
        return slice_attention(*args, precision="ieee")

    eager = fn(*inputs)
    compiled = torch.compile(fn, fullgraph=True)(*inputs)
    torch.testing.assert_close(compiled, eager, rtol=1e-5, atol=1e-6)
    for g, w in zip(
        torch.autograd.grad(compiled.sum(), inputs),
        torch.autograd.grad(eager.sum(), inputs),
        strict=True,
    ):
        assert (g - w).abs().max() <= 1e-4 * w.abs().max()  # float32 sums in another order
