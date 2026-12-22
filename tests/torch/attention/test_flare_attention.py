# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from physicsnemo_ops.torch.attention.flare_attention import flare_attention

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


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_many_latents_on_gpu(dtype):
    """2048 latents (the FLARE paper's largest M): forward and gradients."""
    gen = torch.Generator().manual_seed(0)
    shapes = ((1, 4, 2048, 16), (2, 3000, 4, 16), (2, 3000, 4, 16))
    inputs = tuple(torch.randn(s, generator=gen).cuda().requires_grad_(True) for s in shapes)
    want = plain(*inputs)
    want_grads = torch.autograd.grad(want.square().sum(), inputs)
    low = tuple(t.detach().to(dtype).requires_grad_(True) for t in inputs)
    out = flare_attention(*low)
    grads = torch.autograd.grad(out.float().square().sum(), low)
    tol = 5e-2 if dtype is torch.bfloat16 else 5e-3
    assert (out.float() - want).abs().max() <= tol * want.abs().max()
    for name, g, w in zip(NAMES, grads, want_grads, strict=True):
        assert (g.float() - w).abs().max() <= 2 * tol * w.abs().max(), name


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("n", [40_000, 40_013])
def test_many_points_on_gpu(dtype, n):
    """Many points per cloud (an uneven count too): forward and gradients."""
    gen = torch.Generator().manual_seed(0)
    shapes = ((1, 4, 64, 16), (2, n, 4, 16), (2, n, 4, 16))
    inputs = tuple(torch.randn(s, generator=gen).cuda().requires_grad_(True) for s in shapes)
    want = plain(*inputs)
    want_grads = torch.autograd.grad(want.square().sum(), inputs)
    low = tuple(t.detach().to(dtype).requires_grad_(True) for t in inputs)
    out = flare_attention(*low)
    grads = torch.autograd.grad(out.float().square().sum(), low)
    tol = 5e-2 if dtype is torch.bfloat16 else 5e-3
    assert (out.float() - want).abs().max() <= tol * want.abs().max()
    for name, g, w in zip(NAMES, grads, want_grads, strict=True):
        assert (g.float() - w).abs().max() <= 2 * tol * w.abs().max(), name


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_token_major_gradients_keep_their_layout(dtype):
    """Keys and values viewed from (B, N, H, D) features can get gradients in that layout."""
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(2, 4, 64, 16, generator=gen).to("cuda", dtype)
    k, v = (
        torch.randn(2, 3000, 4, 16, generator=gen).to("cuda", dtype).transpose(1, 2)
        for _ in range(2)
    )
    out, lse = torch.ops.physicsnemo_ops.attn_lse_reduce(q, k, v, 0.25, "tf32")
    args = (q, k, v, out, lse, torch.randn_like(out), 0.25, "tf32", True, True)
    bwd = torch.ops.physicsnemo_ops.attn_lse_reduce_backward
    _, dk, dv = bwd(*args)
    assert dk.stride() == k.stride() and dv.stride() == v.stride()
    torch.library.opcheck(bwd, args)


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


# FLARE++ (Puri et al., arXiv 2608.11519, Table 2): queries synthesized from the input.

PLUS_NAMES = (
    "queries", "keys", "values", "seeds", "synth_keys", "gate_logit",
    "key_norm_weight", "key_norm_bias", "seed_norm_weight", "seed_norm_bias",
)  # fmt: skip


def plain_norm(x, norm, weight=None, bias=None):
    """Per-head norm over D in plain torch, with the default epsilons."""
    if norm == "rms":
        return torch.nn.functional.rms_norm(x, x.shape[-1:], weight, eps=1e-6)
    return torch.nn.functional.layer_norm(x, x.shape[-1:], weight, bias, eps=1e-5)


def plain_plus(
    q, k, v, seeds, synth, gate, kw=None, kb=None, sw=None, sb=None, norm="rms", scale=None
):
    """FLARE++ in plain torch: synthesis, gated anchor, then FLARE's two steps."""
    b = k.shape[0]
    k, synth = plain_norm(k, norm, kw, kb).transpose(1, 2), plain_norm(synth, norm).transpose(1, 2)
    seeds = plain_norm(seeds, norm, sw, sb).expand(b, -1, -1, -1)
    q = plain_norm(q, norm) + torch.sigmoid(gate).view(1, -1, 1, 1) * sdpa(
        seeds, synth, synth, scale=scale
    )
    pooled = sdpa(q, k, v.transpose(1, 2), scale=scale)
    return sdpa(k, q, pooled, scale=scale).transpose(1, 2)


def make_plus(device, dtype=torch.float32, n=500, norm="rms", seed=0):
    """FLARE++ inputs for 2 clouds: shared anchor and seeds, H=4, S=8, D=16."""
    gen = torch.Generator().manual_seed(seed)
    shapes = [(1, 4, 8, 16), (2, n, 4, 16), (2, n, 4, 16), (1, 4, 8, 16), (2, n, 4, 16), (4,)]
    shapes += [(16,)] * 4
    out = [torch.randn(s, generator=gen) for s in shapes]
    out[6], out[8] = 1 + 0.5 * out[6], 1 + 0.5 * out[8]  # norm scales near 1
    if norm == "rms":
        out[7] = out[9] = None
    return tuple(
        None if t is None else t.to(device=device, dtype=dtype).requires_grad_(True) for t in out
    )


def call_plus(inputs, norm="rms", **kw):
    q, k, v, seeds, synth, gate, kw_, kb, sw, sb = inputs
    return flare_attention(
        q, k, v, seeds=seeds, synth_keys=synth, gate_logit=gate, norm=norm,
        key_norm_weight=kw_, key_norm_bias=kb, seed_norm_weight=sw, seed_norm_bias=sb, **kw,
    )  # fmt: skip


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("norm", ["rms", "layer"])
@pytest.mark.parametrize("scale", [None, 1.0])
def test_plus_matches_plain_torch(device, norm, scale):
    inputs = make_plus(device, norm=norm)
    out = call_plus(inputs, norm, scale=scale, precision="ieee")
    want = plain_plus(*inputs, norm=norm, scale=scale)
    assert out.shape == want.shape and out.dtype == torch.float32
    torch.testing.assert_close(out, want, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("norm", ["rms", "layer"])
def test_plus_gradients_match_plain_torch(device, norm):
    inputs = make_plus(device, torch.float64, norm=norm)
    leaves = [t for t in inputs if t is not None]
    names = [n for n, t in zip(PLUS_NAMES, inputs, strict=True) if t is not None]
    got = torch.autograd.grad(call_plus(inputs, norm, precision="ieee").square().sum(), leaves)
    want = torch.autograd.grad(plain_plus(*inputs, norm=norm).square().sum(), leaves)
    for name, g, w in zip(names, got, want, strict=True):
        assert (g - w).abs().max() <= 1e-5 * w.abs().max(), name


def test_plus_closed_gate_is_normalized_flare():
    """A closed gate leaves N0(queries): FLARE with the query and key norms."""
    q, k, v, seeds, synth, gate, kw, _, sw, _ = make_plus("cpu")
    closed = torch.full_like(gate, -1e4)
    out = flare_attention(q, k, v, seeds=seeds, synth_keys=synth, gate_logit=closed, norm="rms",
                          key_norm_weight=kw, seed_norm_weight=sw, precision="ieee")  # fmt: skip
    want = flare_attention(q, k, v, norm="rms", key_norm_weight=kw, precision="ieee")
    torch.testing.assert_close(out, want, rtol=1e-5, atol=1e-6)


def test_norm_none_keeps_flare():
    """No FLARE++ arguments and no norm: the original two-step result."""
    inputs = make("cpu")
    torch.testing.assert_close(
        flare_attention(*inputs, norm=None, precision="ieee"), plain(*inputs), rtol=1e-4, atol=1e-5
    )


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"seeds": "q"}, "all of seeds"),
        ({"norm": "batch"}, "norm must be"),
        ({"key_norm_weight": "w"}, "need norm"),
        ({"norm": "rms", "key_norm_bias": "w"}, "no bias"),
        ({"norm": "rms", "seed_norm_weight": "w"}, "need FLARE"),
        ({"norm": "rms", "key_norm_weight": "q"}, "key_norm_weight must have shape"),
    ],
)
def test_plus_rejects_bad_arguments(kwargs, match):
    q, k, v = make("cpu")
    w = torch.ones(16)
    kwargs = {key: {"q": q, "w": w}.get(val, val) for key, val in kwargs.items()}
    with pytest.raises(ValueError, match=match):
        flare_attention(q, k, v, **kwargs)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_plus_default_precision_on_gpu(dtype):
    """Default precision and 16-bit points (parameters stay float32)."""
    inputs = make_plus("cuda", n=4000)
    want = plain_plus(*inputs)
    q, k, v, seeds, synth, gate, kw, kb, sw, sb = (
        None if t is None else t.detach() for t in inputs
    )
    out = call_plus((q, k.to(dtype), v.to(dtype), seeds, synth.to(dtype), gate, kw, kb, sw, sb))
    assert out.dtype == dtype
    tol = 5e-3 if dtype is torch.float32 else 5e-2
    assert (out.float() - want).abs().max() <= tol * want.abs().max()


@pytest.mark.parametrize("device", DEVICES)
def test_plus_compiled_matches_eager(device):
    inputs = make_plus(device)
    leaves = [t for t in inputs if t is not None]
    torch._dynamo.reset()

    def fn(*args):
        return call_plus(args, precision="ieee")

    eager = fn(*inputs)
    compiled = torch.compile(fn, fullgraph=True)(*inputs)
    torch.testing.assert_close(compiled, eager, rtol=1e-5, atol=1e-6)
    for g, w in zip(
        torch.autograd.grad(compiled.sum(), leaves),
        torch.autograd.grad(eager.sum(), leaves),
        strict=True,
    ):
        assert (g - w).abs().max() <= 1e-4 * w.abs().max()


@pytest.mark.gpu
def test_double_backward_on_gpu():
    """Second derivatives (create_graph=True) match plain torch for FLARE and FLARE++."""
    inputs = make("cuda", torch.float32, n=200)
    out = flare_attention(*inputs, precision="ieee")
    g = torch.autograd.grad(out.square().sum(), inputs, create_graph=True)
    gg = torch.autograd.grad(sum(x.square().sum() for x in g), inputs)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        want = plain(*inputs)
        wg = torch.autograd.grad(want.square().sum(), inputs, create_graph=True)
        wgg = torch.autograd.grad(sum(x.square().sum() for x in wg), inputs)
    for name, a, b in zip(NAMES, gg, wgg, strict=True):
        assert (a - b).abs().max() <= 1e-4 * b.abs().max(), name

    p_in = make_plus("cuda", torch.float32, n=200, norm="rms")
    active = [(n, t) for n, t in zip(PLUS_NAMES, p_in, strict=True) if t is not None]
    p_tensors = tuple(t for _, t in active)
    p_out = call_plus(p_in, norm="rms", precision="ieee")
    pg = torch.autograd.grad(p_out.square().sum(), p_tensors, create_graph=True)
    pgg = torch.autograd.grad(sum(x.square().sum() for x in pg), p_tensors)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        p_want = plain_plus(*p_in, norm="rms")
        pwg = torch.autograd.grad(p_want.square().sum(), p_tensors, create_graph=True)
        pwgg = torch.autograd.grad(sum(x.square().sum() for x in pwg), p_tensors)
    for (name, _), a, b in zip(active, pgg, pwgg, strict=True):
        assert (a - b).abs().max() <= 1e-4 * b.abs().max(), name


@pytest.mark.gpu
def test_vmap_on_gpu():
    """functorch.vmap works on CUDA (bypasses the eager fused autograd path cleanly)."""
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(3, 1, 4, 8, 16, generator=gen).cuda()
    k = torch.randn(3, 2, 100, 4, 16, generator=gen).cuda()
    v = torch.randn(3, 2, 100, 4, 16, generator=gen).cuda()
    got = torch.vmap(lambda qi, ki, vi: flare_attention(qi, ki, vi, precision="ieee"))(q, k, v)
    want = torch.stack([plain(q[i], k[i], v[i]) for i in range(3)])
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
