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

"""attn_apply key_bias: softmax_s(kq . keys * scale + key_bias) @ values. Forward and
backward against the exact fp32 composite, zero bias equal to no bias, repeatable
gradients, fallbacks to the composite, batch-expanded bias views, scale 0, precision
under torch's TF32 flag, f64 gradcheck, argument checks, opcheck and torch.compile."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")


def make(batch=2, n=1500, heads=4, n_keys=128, dim=40, dtype=None, device="cuda", seed=0):
    """Token-major queries, batch-expanded keys (FLARE latents), values."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    dtype = dtype or torch.bfloat16
    kq = torch.randn(batch, n, heads, dim, generator=g).to(device, dtype)
    keys = torch.randn(1, heads, n_keys, dim, generator=g).to(device, dtype)
    values = torch.randn(batch, heads, n_keys, dim, generator=g).to(device, dtype)
    return kq, keys.expand(batch, -1, -1, -1), values


def bias(batch, heads, n_keys, device="cuda", seed=1, scale=2.0):
    """Random f32 key bias."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(batch, heads, n_keys, generator=g) * scale).to(device)


def rel(a, b):
    """Relative Frobenius error."""
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30)).item()


@pytest.mark.gpu
@pytest.mark.torch
class TestForward:
    @pytest.mark.parametrize("kb_batch", [1, 2])
    def test_backend_matches_composite(self, kb_batch):
        from physicsnemo_ops.torch.attention import _apply_composite, _apply_impl

        kq, keys, values = make()
        kb = bias(kb_batch, 4, 128)
        out, lse = _apply_impl(kq, keys, values, 0.3, want_lse=True, key_bias=kb)
        ref_out, ref_lse = _apply_composite(kq, keys, values, kb, 0.3)
        assert rel(out, ref_out) < 1e-2
        assert (lse - ref_lse).abs().max().item() < 1e-2

    def test_large_outlier_bias_matches_composite(self):
        """One key with a bias far above the others still matches the composite."""
        from physicsnemo_ops.torch.attention import _apply_composite, _apply_impl

        kq, keys, values = make()
        kb = torch.zeros(2, 4, 128, device="cuda")
        kb[..., -1] = 120.0
        out, _ = _apply_impl(kq, keys, values, 0.3, want_lse=True, key_bias=kb)
        ref, _ = _apply_composite(kq, keys, values, kb, 0.3)
        assert rel(out, ref) < 1e-2

    def test_zero_bias_is_bitwise_no_bias(self):
        from physicsnemo_ops.torch.attention import _apply_impl

        kq, keys, values = make()
        a, _ = _apply_impl(kq, keys, values, 0.3, want_lse=True)
        b, _ = _apply_impl(
            kq, keys, values, 0.3, want_lse=True, key_bias=torch.zeros(1, 4, 128, device="cuda")
        )
        assert torch.equal(a, b)


@pytest.mark.gpu
@pytest.mark.torch
class TestBackward:
    @pytest.mark.parametrize(("dim", "kb_batch"), [(40, 1), (40, 2), (24, 1)])
    def test_backend_backward_matches_composite(self, dim, kb_batch):
        from physicsnemo_ops.torch.attention import (
            _apply_backend_backward,
            _apply_bias_backward,
            _apply_impl,
        )

        kq, keys, values = make(dim=dim)
        kb = bias(kb_batch, 4, 128)
        out, lse = _apply_impl(kq, keys, values, 0.3, want_lse=True, key_bias=kb)
        grad = torch.randn_like(out)
        ours = _apply_backend_backward(kq, keys, values, out, lse, 0.3, grad, "tf32", key_bias=kb)
        ref = _apply_bias_backward(kq, keys, values, kb, 0.3, grad)
        assert rel(ours[0], ref[0]) < 1e-2  # dkq
        assert rel(ours[1].sum(0), ref[1].sum(0)) < 1e-2  # dkeys (batch-expanded keys)
        assert rel(ours[2], ref[2]) < 1e-2  # dvalues
        assert ours[3].shape == kb.shape and rel(ours[3], ref[3]) < 1e-2  # dkey_bias
        again = _apply_backend_backward(kq, keys, values, out, lse, 0.3, grad, "tf32", key_bias=kb)
        assert all(torch.equal(a, b) for a, b in zip(ours, again, strict=True))

    def test_zero_bias_other_grads_bitwise_no_bias(self):
        from physicsnemo_ops.torch.attention import _apply_backend_backward, _apply_impl

        kq, keys, values = make()
        kb = torch.zeros(1, 4, 128, device="cuda")
        out, lse = _apply_impl(kq, keys, values, 0.3, want_lse=True)
        grad = torch.randn_like(out)
        with_bias = _apply_backend_backward(
            kq, keys, values, out, lse, 0.3, grad, "tf32", key_bias=kb
        )
        without = _apply_backend_backward(kq, keys, values, out, lse, 0.3, grad, "tf32")
        assert all(torch.equal(a, b) for a, b in zip(with_bias[:3], without, strict=True))

    def test_head_dim_32_matches_composite_backward(self):
        """D = 32: the public op's gradients match the exact composite backward."""
        from physicsnemo_ops.torch import attn_apply
        from physicsnemo_ops.torch.attention import _apply_bias_backward

        kq, keys, values = make(dim=32)
        kb = bias(1, 4, 128).requires_grad_(True)
        kq = kq.detach().requires_grad_(True)
        out = attn_apply(kq, keys, values, scale=0.3, key_bias=kb)
        grad = torch.randn_like(out)
        out.backward(grad)
        ref = _apply_bias_backward(kq.detach(), keys, values, kb.detach(), 0.3, grad)
        assert rel(kq.grad, ref[0]) < 1e-2 and rel(kb.grad, ref[3]) < 1e-2

    def test_expanded_per_batch_bias(self):
        """A (B, H, S) bias that is a batch-expanded view gets a (B, H, S) gradient."""
        from physicsnemo_ops.torch import attn_apply
        from physicsnemo_ops.torch.attention import (
            _apply_backend_backward,
            _apply_bias_backward,
            _apply_impl,
        )

        kq, keys, values = make()
        kb = bias(1, 4, 128).expand(2, -1, -1)
        out, lse = _apply_impl(kq, keys, values, 0.3, want_lse=True, key_bias=kb)
        grad = torch.randn_like(out)
        ours = _apply_backend_backward(kq, keys, values, out, lse, 0.3, grad, "tf32", key_bias=kb)
        ref = _apply_bias_backward(kq, keys, values, kb, 0.3, grad)
        assert ours[3].shape == (2, 4, 128) and rel(ours[3], ref[3]) < 1e-2

        base = bias(1, 4, 128).requires_grad_(True)
        out = attn_apply(kq, keys, values, scale=0.3, key_bias=base.expand(2, -1, -1))
        out.backward(grad)
        assert base.grad.shape == base.shape and rel(base.grad, ref[3].sum(0, keepdim=True)) < 1e-2

    @pytest.mark.parametrize("dim", [40, 32])
    def test_zero_scale(self, dim):
        """scale = 0 is softmax(key_bias) @ values."""
        from physicsnemo_ops.torch import attn_apply

        kq, keys, values = make(dim=dim)
        kq = kq.detach().requires_grad_(True)
        kb = bias(1, 4, 128).requires_grad_(True)
        out = attn_apply(kq, keys, values, scale=0.0, key_bias=kb)
        ref = torch.einsum("hs,bhsd->bhd", torch.softmax(kb.detach()[0], -1), values.float())
        assert torch.isfinite(out).all()
        assert rel(out, ref[:, None].expand_as(out)) < 1e-2
        out.float().pow(2).mean().backward()
        assert torch.isfinite(kb.grad).all() and torch.isfinite(kq.grad).all()
        assert kq.grad.abs().max().item() == 0.0  # d out / d kq carries the scale

    def test_offset_view_operands_fall_back(self):
        """kq that is an offset view of a wider tensor: the public op returns the
        composite's gradients."""
        from physicsnemo_ops.torch import attn_apply
        from physicsnemo_ops.torch.attention import (
            _apply_backend_backward,
            _apply_bias_backward,
            _apply_composite,
            _apply_impl,
        )

        kq_full, keys_full, values_full = make(dim=44)
        keys, values = keys_full[..., 4:], values_full[..., 4:].contiguous()
        kq = kq_full[..., 4:].detach().requires_grad_(True)  # D = 40
        kb = bias(1, 4, 128).requires_grad_(True)
        out, lse = _apply_impl(kq.detach(), keys, values, 0.3, want_lse=True, key_bias=kb.detach())
        grad = torch.randn_like(out)
        with pytest.raises(ValueError):
            _apply_backend_backward(
                kq.detach(), keys, values, out, lse, 0.3, grad, "tf32", key_bias=kb.detach()
            )
        attn_apply(kq, keys, values, scale=0.3, key_bias=kb).backward(grad)
        o, _ = _apply_composite(kq.detach(), keys, values, kb.detach(), 0.3)
        ref = _apply_bias_backward(kq.detach(), keys, values, kb.detach(), 0.3, grad)
        assert rel(out, o) < 1e-2
        assert rel(kq.grad, ref[0]) < 1e-2 and rel(kb.grad, ref[3]) < 1e-2

    def test_half_uses_composite(self):
        """f16 with a key bias: the public op matches the composite forward and
        backward."""
        from physicsnemo_ops.torch import attn_apply
        from physicsnemo_ops.torch.attention import (
            _apply_bias_backward,
            _apply_composite,
            _apply_impl,
        )

        kq, keys, values = make(dtype=torch.float16)
        kb = bias(1, 4, 128)
        with pytest.raises(ValueError):
            _apply_impl(kq, keys, values, 0.3, want_lse=True, key_bias=kb)
        kq = kq.detach().requires_grad_(True)
        kb = kb.requires_grad_(True)
        out = attn_apply(kq, keys, values, scale=0.3, key_bias=kb)
        grad = torch.randn_like(out)
        out.backward(grad)
        o, _ = _apply_composite(kq.detach(), keys, values, kb.detach(), 0.3)
        ref = _apply_bias_backward(kq.detach(), keys, values, kb.detach(), 0.3, grad)
        assert torch.equal(out, o)
        assert rel(kq.grad, ref[0]) < 1e-3 and rel(kb.grad, ref[3]) < 1e-3

    def test_public_autograd_end_to_end(self):
        from physicsnemo_ops.torch import attn_apply

        kq, keys, values = make()
        kq = kq.detach().requires_grad_(True)
        keys = keys[:1].detach().requires_grad_(True)
        values = values.detach().requires_grad_(True)
        kb = bias(1, 4, 128).requires_grad_(True)
        out = attn_apply(kq, keys.expand(2, -1, -1, -1), values, scale=0.3, key_bias=kb)
        out.float().pow(2).mean().backward()
        for t in (kq, keys, values, kb):
            assert t.grad is not None and torch.isfinite(t.grad).all()

    def test_composite_backward_route_is_double_differentiable(self, monkeypatch):
        """The PNO_ATTN_BWD composite route is double-differentiable: the bias
        gradient carries a graph and a second derivative runs."""
        from physicsnemo_ops.torch import attn_apply

        monkeypatch.setenv("PNO_ATTN_BWD", "composite")
        kq, keys, values = make(n=200)
        kq = kq.detach().requires_grad_(True)
        kb = bias(1, 4, 128).requires_grad_(True)
        out = attn_apply(kq, keys, values, scale=0.3, key_bias=kb)
        (gb,) = torch.autograd.grad(out.float().pow(2).sum(), kb, create_graph=True)
        assert gb.requires_grad
        (gq,) = torch.autograd.grad(gb.pow(2).sum(), kq)
        assert torch.isfinite(gq).all() and gq.abs().max().item() > 0


@pytest.mark.torch
class TestComposite:
    def test_gradcheck_cpu_f64(self):
        from physicsnemo_ops.torch import attn_apply

        kq, keys, values = make(
            batch=1, n=7, heads=2, n_keys=5, dim=4, dtype=torch.float64, device="cpu"
        )
        kb = bias(1, 2, 5, device="cpu").double()
        args = [t.detach().clone().requires_grad_(True) for t in (kq, keys, values, kb)]

        def fn(q, k, v, b):
            return attn_apply(q, k, v, scale=0.7, key_bias=b)

        torch.autograd.gradcheck(fn, args)
        torch.autograd.gradgradcheck(fn, args)

    def test_f64_grads_match_torch_with_large_bias_offset(self):
        """A bias offset far above the logits must not cost f64 gradients
        precision."""
        from physicsnemo_ops.torch import attn_apply

        kq, keys, values = make(
            batch=2, n=9, heads=2, n_keys=6, dim=4, dtype=torch.float64, device="cpu"
        )
        kb = bias(1, 2, 6, device="cpu").double() + 1e4
        args = [t.detach().clone().requires_grad_(True) for t in (kq, keys, values, kb)]
        refs = [t.detach().clone().requires_grad_(True) for t in (kq, keys, values, kb)]
        out = attn_apply(*args[:3], scale=0.7, key_bias=args[3])
        logits = torch.einsum("bnhd,bhsd->bnhs", refs[0], refs[1]) * 0.7 + refs[3][:, None]
        ref = torch.einsum("bnhs,bhsd->bnhd", torch.softmax(logits, -1), refs[2])
        grad = torch.randn_like(ref)
        got = torch.autograd.grad(out, args, grad)
        want = torch.autograd.grad(ref, refs, grad)
        for a, b in zip(got, want, strict=True):
            torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-12)

    def test_bad_bias_shape(self):
        from physicsnemo_ops.torch import attn_apply

        kq, keys, values = make(device="cpu", dtype=torch.float32)
        with pytest.raises(ValueError, match="key_bias"):
            attn_apply(kq, keys, values, key_bias=torch.zeros(4, 128))
        with pytest.raises(ValueError, match="batch"):
            attn_apply(kq, keys, values, key_bias=torch.zeros(3, 4, 128))

    @pytest.mark.gpu
    def test_bias_on_other_device(self):
        from physicsnemo_ops.torch import attn_apply

        kq, keys, values = make(n=64)
        with pytest.raises(ValueError, match="device"):
            attn_apply(kq, keys, values, key_bias=torch.zeros(1, 4, 128))

    def test_composite_chunks_by_batch(self, monkeypatch):
        """The token chunk shrinks with the batch; results do not depend on it."""
        from physicsnemo_ops.torch import attention

        kq, keys, values = make(batch=3, n=50, dtype=torch.float64, device="cpu")
        kb = bias(3, 4, 128, device="cpu").double()
        ref = attention._apply_composite(kq, keys, values, kb, 0.3)
        monkeypatch.setattr(attention, "_BIAS_CHUNK", 7)  # 2 tokens per chunk at B = 3
        out = attention._apply_composite(kq, keys, values, kb, 0.3)
        torch.testing.assert_close(out[0], ref[0], rtol=0, atol=1e-12)
        torch.testing.assert_close(out[1], ref[1], rtol=0, atol=1e-6)

    @pytest.mark.gpu
    @pytest.mark.parametrize("dim", [40, 32])
    def test_composite_honors_precision(self, dim):
        """fp32 precision="ieee" stays fp32-accurate while torch's flag allows TF32."""
        from physicsnemo_ops.torch import attn_apply

        kq, keys, values = make(batch=1, n=700, dim=dim, dtype=torch.float32)
        kb = bias(1, 4, 128)
        args = [t.detach().clone().requires_grad_(True) for t in (kq, keys, values, kb)]
        grad = torch.randn(kq.shape, device="cuda")
        saved = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            out = attn_apply(*args[:3], scale=0.3, key_bias=args[3], precision="ieee")
            out.backward(grad)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = saved
        ref_args = [t.detach().double().requires_grad_(True) for t in (kq, keys, values, kb)]
        ref = attn_apply(*ref_args[:3], scale=0.3, key_bias=ref_args[3])
        ref.backward(grad.double())
        assert rel(out, ref) < 1e-5
        for a, r in zip(args, ref_args, strict=True):
            assert rel(a.grad, r.grad) < 1e-5

    @pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
    def test_composite_output_is_contiguous(self, device):
        """A token-major view of head-major queries: the composite returns the
        contiguous layout the fake rule declares, so fullgraph compile holds."""
        from physicsnemo_ops.torch import attn_apply
        from physicsnemo_ops.torch.attention import _attn_apply_bias_op

        torch._dynamo.reset()
        q, keys, values = make(n=50, dtype=torch.float32, device=device)
        kq = q.transpose(1, 2).contiguous().transpose(1, 2)  # (B, N, H, D), head-major storage
        kb = bias(1, 4, 128, device=device)
        out, _ = _attn_apply_bias_op(kq, keys, values, kb, 0.3, "ieee")
        assert out.is_contiguous()

        def fn(t):
            return attn_apply(t, keys, values, scale=0.3, precision="ieee", key_bias=kb)

        torch.testing.assert_close(torch.compile(fn, fullgraph=True)(kq), fn(kq))

    @pytest.mark.gpu
    def test_opcheck_and_compile(self):
        from physicsnemo_ops.torch import attn_apply
        from physicsnemo_ops.torch.attention import _attn_apply_bias_op

        kq, keys, values = make(n=300)
        kb = bias(1, 4, 128)
        torch.library.opcheck(
            _attn_apply_bias_op,
            (kq, keys.contiguous(), values, kb, 0.3, "tf32"),
            test_utils=("test_schema", "test_faketensor"),
        )

        def fn(q):
            return attn_apply(q, keys, values, scale=0.3, key_bias=kb) * 2

        compiled = torch.compile(fn, fullgraph=True)
        torch.testing.assert_close(compiled(kq), fn(kq))
