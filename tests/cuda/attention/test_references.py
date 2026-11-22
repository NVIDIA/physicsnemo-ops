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


"""The CuPy attention ops added for parity with torch, and the CuPy reference
compositions, against the torch frontend on the same arrays."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
cupy = pytest.importorskip("cupy")

import physicsnemo_ops.cuda as pc  # noqa: E402
import physicsnemo_ops.torch as pt  # noqa: E402
from physicsnemo_ops.cuda.attention.flare_attention import flare_attention  # noqa: E402
from physicsnemo_ops.cuda.attention.physics_attention import slice_attention  # noqa: E402
from physicsnemo_ops.torch.attention.flare_attention import (  # noqa: E402
    flare_attention as torch_flare,
)
from physicsnemo_ops.torch.attention.physics_attention import (  # noqa: E402
    slice_attention as torch_slice,
)

pytestmark = [pytest.mark.gpu, pytest.mark.torch]

B, N, H, D, S = 2, 3001, 4, 16, 8


def rand(*shape, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, generator=gen, device="cuda")


def to_cupy(t):
    return cupy.from_dlpack(t.detach().contiguous())


def close(got, want, tol=2e-3):
    got = torch.from_dlpack(got).float()
    want = want.detach().float()
    assert got.shape == want.shape
    assert (got - want).abs().max() <= tol * want.abs().max()


def test_ops_match_torch():
    kq, keys, values = rand(B, N, H, D), rand(B, H, S, D, seed=1), rand(B, H, S, D, seed=2)
    key_bias = rand(1, H, S, seed=3)
    close(
        pc.attn_apply(*map(to_cupy, (kq, keys, values)), scale=0.5, key_bias=to_cupy(key_bias)),
        pt.attn_apply(kq, keys, values, scale=0.5, key_bias=key_bias),
    )
    logits, fx, bias = rand(B, N, H, S, seed=4), rand(B, N, H, D, seed=5), rand(H, S, seed=6)
    scale = torch.linspace(0.5, 2.0, H, device="cuda")
    got = pc.slice_attn_softmax_reduce(
        *map(to_cupy, (logits, fx, bias)), scale=to_cupy(scale), return_weights=True
    )
    want = pt.slice_attn_softmax_reduce(logits, fx, bias, scale=scale, return_weights=True)
    for g, w in zip(got, want, strict=True):
        close(g, w)
    w_slice, b_slice = rand(S, D, seed=7) * 0.3, rand(S, seed=8) * 0.1
    got = pc.slice_attn_flash_encode(*map(to_cupy, (kq, fx, w_slice, b_slice, scale)))
    want = pt.slice_attn_flash_encode(kq, fx, w_slice, b_slice, scale)
    for g, w in zip(got, want, strict=True):
        close(g, w)


def test_slice_attention_matches_torch_reference():
    tensors = (
        rand(B, N, H, D),
        rand(B, N, H, D, seed=1),
        rand(S, D, seed=2) * 0.3,
        rand(S, seed=3) * 0.1,
        torch.tensor([2.0, 1.4, 0.7, 0.2], device="cuda"),
        rand(3 * D, D, seed=4) * 0.25,
    )
    close(slice_attention(*map(to_cupy, tensors)), torch_slice(*tensors))


@pytest.mark.parametrize("scale", [None, 1.0])
def test_flare_attention_matches_torch_reference(scale):
    queries, keys, values = rand(1, H, S, D), rand(B, N, H, D, seed=1), rand(B, N, H, D, seed=2)
    close(
        flare_attention(*map(to_cupy, (queries, keys, values)), scale=scale),
        torch_flare(queries, keys, values, scale=scale),
    )
