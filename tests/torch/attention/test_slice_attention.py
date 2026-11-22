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

"""Slice attention (Transolver PhysicsAttention): the encode/decode pipeline
vs eager PhysicsAttention math, the softmax-reduce precision classes and
routes, and broadcast inputs."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.torch

# (B, N, C, H, S, D)
CONFIGS = {
    "small": (2, 777, 64, 4, 16, 16),
    "odd": (1, 1013, 56, 3, 20, 24),
    "default": (1, 20_000, 256, 8, 32, 32),
}


def rel_err(ours, oracle):
    diff = (ours.double() - oracle).abs().max().item()
    return diff / max(1e-30, oracle.abs().max().item())


def test_softmax_reduce_validation():
    """Calls are validated through the op definition every frontend shares."""
    from physicsnemo_ops.torch import slice_attn_softmax_reduce

    logits, fx = torch.randn(2, 9, 3, 5), torch.randn(2, 9, 3, 7)
    bias, scale = torch.randn(3, 5), torch.rand(1, 1, 3, 1)
    token_partial, norm_partial = slice_attn_softmax_reduce(logits, fx, bias, scale=scale)
    assert token_partial.shape == (2, 3, 5, 7) and norm_partial.shape == (2, 3, 5)
    with pytest.raises(ValueError, match=r"logits \(B, N, H, S\)"):
        slice_attn_softmax_reduce(logits[0], fx[0])
    with pytest.raises(ValueError, match="must share logits'"):
        slice_attn_softmax_reduce(logits, fx[:1])
    with pytest.raises(TypeError, match="fx must match logits' dtype"):
        slice_attn_softmax_reduce(logits, fx.double())
    with pytest.raises(ValueError, match=r"bias must be \(H, S\)"):
        slice_attn_softmax_reduce(logits, fx, bias[0])
    with pytest.raises(ValueError, match="scale must have H = 3 elements"):
        slice_attn_softmax_reduce(logits, fx, scale=torch.rand(2))


@pytest.mark.gpu
def test_softmax_reduce_allow_tf32(attn_route_env):
    """``allow_tf32=True`` (the default precision) runs the TF32 class on
    tensor cores, forward and backward; ``allow_tf32=False`` /
    ``precision="ieee"`` is the exact opt-in."""
    from physicsnemo_ops.torch import slice_attn_softmax_reduce

    attn_route_env(PNO_ATTN_ROUTE=None)
    gen = torch.Generator().manual_seed(17)
    logits = torch.randn(1, 999, 8, 64, generator=gen).cuda().requires_grad_(True)
    fx = torch.randn(1, 999, 8, 64, generator=gen).cuda().requires_grad_(True)

    token_partial, norm_partial = slice_attn_softmax_reduce(logits, fx, allow_tf32=True)
    w = torch.softmax(logits.double(), dim=-1)
    ref = torch.einsum("bnhs,bnhd->bhsd", w, fx.double())
    assert rel_err(token_partial, ref) < 1.5e-3  # TF32 class
    assert rel_err(norm_partial, w.sum(1)) < 2e-4  # fp32 norm

    # differentiable and deterministic
    (token_partial.square().sum() + norm_partial.square().sum()).backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    again = slice_attn_softmax_reduce(logits, fx, allow_tf32=True)
    assert torch.equal(again[0], token_partial)

    assert torch.equal(slice_attn_softmax_reduce(logits, fx)[0], token_partial)  # default
    exact = slice_attn_softmax_reduce(logits, fx, precision="ieee")
    assert rel_err(exact[0], ref) < 2e-4  # ieee class
    assert not torch.equal(exact[0], token_partial)
    assert torch.equal(slice_attn_softmax_reduce(logits, fx, allow_tf32=False)[0], exact[0])
    attn_route_env(PNO_ATTN_ROUTE="exact")
    forced = slice_attn_softmax_reduce(logits, fx, allow_tf32=True)
    assert torch.equal(forced[0], exact[0])  # the exact route wins


@pytest.mark.gpu
def test_softmax_reduce_broadcast_fx_matches_contiguous():
    """A batch-broadcast fx (stride 0) must equal the materialized tensor."""
    import torch
    from physicsnemo_ops.torch import slice_attn_softmax_reduce

    torch.manual_seed(0)
    logits = torch.randn(3, 2048, 4, 32, device="cuda", dtype=torch.bfloat16)
    fx = torch.randn(1, 2048, 4, 32, device="cuda", dtype=torch.bfloat16).expand(3, 2048, 4, 32)
    got = slice_attn_softmax_reduce(logits, fx)
    ref = slice_attn_softmax_reduce(logits, fx.contiguous())
    for g, r in zip(got, ref, strict=True):
        assert torch.equal(g, r)
    # Token-broadcast fx likewise.
    fx_t = torch.randn(3, 1, 4, 32, device="cuda", dtype=torch.bfloat16).expand(3, 2048, 4, 32)
    got = slice_attn_softmax_reduce(logits, fx_t)
    ref = slice_attn_softmax_reduce(logits, fx_t.contiguous())
    for g, r in zip(got, ref, strict=True):
        assert torch.equal(g, r)


@pytest.mark.gpu
def test_softmax_reduce_precision_class_is_shared_by_forward_and_backward(attn_route_env):
    """A call leaving precision unset runs the same forward AND backward
    precision class as allow_tf32=True (tf32 default, also under the
    auto route); an explicit per-call value wins; PNO_ATTN_ROUTE=exact
    moves the default to exact."""
    import torch
    from physicsnemo_ops.torch import slice_attn_softmax_reduce

    torch.manual_seed(0)
    logits = torch.randn(1, 4096, 4, 32, device="cuda")
    fx = torch.randn(1, 4096, 4, 32, device="cuda")

    def run(allow_tf32):
        lg = logits.clone().requires_grad_(True)
        f = fx.clone().requires_grad_(True)
        tok, norm = slice_attn_softmax_reduce(lg, f, allow_tf32=allow_tf32)
        (tok.square().sum() + norm.square().sum()).backward()
        return tok.detach(), lg.grad, f.grad

    attn_route_env(PNO_ATTN_ROUTE=None)
    explicit = run(True)
    exact = run(False)
    for a, b in zip(explicit, run(None), strict=True):
        assert torch.equal(a, b)
    attn_route_env(PNO_ATTN_ROUTE="auto")
    via_env = run(None)
    for a, b in zip(explicit, via_env, strict=True):
        assert torch.equal(a, b)
    for a, b in zip(exact, run(False), strict=True):
        assert torch.equal(a, b)  # explicit ieee beats the env default
    # The exact route forces the exact forward even for tf32 calls.
    attn_route_env(PNO_ATTN_ROUTE="exact")
    assert torch.equal(run(True)[0], exact[0])
    for a, b in zip(exact, run(None), strict=True):
        assert torch.equal(a, b)
    # Same math, different precision classes: TF32 forward vs exact fp32.
    assert not torch.equal(exact[0], explicit[0])
    assert rel_err(explicit[0], exact[0].double()) < 2e-3
    assert rel_err(explicit[1], exact[1].double()) < 2e-2
