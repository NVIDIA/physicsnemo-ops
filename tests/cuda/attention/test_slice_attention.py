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

"""Slice attention (Transolver PhysicsAttention) and the attention ops: parity
vs an fp64 oracle of the reference math, sums over token shards vs the full
result, repeatability, strided and offset views, and odd token counts."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from support.common import PRECISION_TOL

pytestmark = pytest.mark.torch


# max|ours - oracle| / max|oracle| bounds per input dtype.
ENCODE_TOL = {
    torch.float64: 1e-12,
    torch.float32: 2e-4,
    torch.float16: 2e-4,
    torch.bfloat16: 2e-4,
}
FLOATS = [torch.float32, torch.float64, torch.float16, torch.bfloat16]


def rel_err(ours, oracle):
    diff = (ours.double() - oracle).abs().max().item()
    return diff / max(1e-30, oracle.abs().max().item())


# Softmax reduce/apply tolerances per input dtype. fp32 tests pass
# precision="ieee"; the tf32 default is tested separately.
HALF_TOL = {
    torch.float64: 1e-12,
    torch.float32: 2e-4,  # the tests pass precision="ieee"
    torch.float16: 2e-3,
    torch.bfloat16: 2e-2,
}


LSE_TOL = {
    torch.float32: 5e-3,  # TF32 class at unit-scale logits
    torch.float16: 5e-3,
    torch.bfloat16: 2e-2,
}


def lse_oracle(q, k, v, scale):
    """fp64 oracle: attention output and log-sum-exp."""
    logits = torch.einsum("bhsd,bhnd->bhsn", q.double(), k.double()) * scale
    w = torch.softmax(logits, dim=-1)
    out = torch.einsum("bhsn,bhnd->bhsd", w, v.double())
    return out, torch.logsumexp(logits, dim=-1)


def _offset_view(t):
    """Same values, contiguous, starting one element into a flat buffer
    (x[1:] of the buffer, reshaped)."""
    flat = torch.empty(t.numel() + 1, dtype=t.dtype, device=t.device)
    flat[1:].copy_(t.reshape(-1))
    view = flat[1:].view(t.shape)
    assert view.is_contiguous()
    return view


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", FLOATS)
def test_softmax_reduce_matches_oracle(dtype):
    """Softmax-reduce building block of encode (the caller runs the projections)."""
    from physicsnemo_ops.cuda import slice_attn_softmax_reduce

    batch, n, heads, slices, dim_head = 2, 777, 4, 20, 24
    gen = torch.Generator().manual_seed(3)
    logits = torch.randn(batch, n, heads, slices, generator=gen).to(dtype).cuda()
    fx = torch.randn(batch, n, heads, dim_head, generator=gen).to(dtype).cuda()
    # fp32 at ieee (the tf32 default is tested below).
    token_partial, norm_partial = slice_attn_softmax_reduce(logits, fx, precision="ieee")

    w = torch.softmax(logits.double(), dim=-1)
    ref_token = torch.einsum("bnhs,bnhd->bhsd", w, fx.double())
    # 16-bit inputs: the tolerance tracks the input dtype.
    tol = HALF_TOL[dtype] if dtype in (torch.float16, torch.bfloat16) else ENCODE_TOL[dtype]
    assert rel_err(token_partial, ref_token) < tol
    assert rel_err(norm_partial, w.sum(1)) < ENCODE_TOL[dtype]


@pytest.mark.gpu
def test_softmax_reduce_exact_route_keeps_fp32_accuracy(attn_route_env):
    """A forced exact route keeps exact fp32 numerics (2e-4 class) even when
    the call allows TF32."""
    from physicsnemo_ops.cuda import slice_attn_softmax_reduce

    attn_route_env(PNO_ATTN_ROUTE="slice_reduce=exact")
    batch, n, heads, slices, dim_head = 2, 777, 4, 20, 24
    gen = torch.Generator().manual_seed(3)
    logits = torch.randn(batch, n, heads, slices, generator=gen).cuda()
    fx = torch.randn(batch, n, heads, dim_head, generator=gen).cuda()
    token_partial, norm_partial = slice_attn_softmax_reduce(logits, fx, precision="tf32")
    w = torch.softmax(logits.double(), dim=-1)
    ref_token = torch.einsum("bnhs,bnhd->bhsd", w, fx.double())
    assert rel_err(token_partial, ref_token) < ENCODE_TOL[torch.float32]
    assert rel_err(norm_partial, w.sum(1)) < ENCODE_TOL[torch.float32]


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("shape", [(2, 1013, 8, 32, 32), (1, 777, 4, 16, 16)])
def test_softmax_reduce_ieee_matches_oracle_and_repeats(shape, dtype):
    """ieee precision vs the oracle, odd N included; repeat calls are identical."""
    from physicsnemo_ops.cuda import slice_attn_softmax_reduce

    batch, n, heads, slices, dim_head = shape
    gen = torch.Generator().manual_seed(13)
    logits = torch.randn(batch, n, heads, slices, generator=gen).to(dtype).cuda()
    fx = torch.randn(batch, n, heads, dim_head, generator=gen).to(dtype).cuda()
    token_partial, norm_partial = slice_attn_softmax_reduce(logits, fx, precision="ieee")

    w = torch.softmax(logits.double(), dim=-1)
    ref_token = torch.einsum("bnhs,bnhd->bhsd", w, fx.double())
    assert rel_err(token_partial, ref_token) < HALF_TOL[dtype]
    assert rel_err(norm_partial, w.sum(1)) < HALF_TOL[dtype]

    again = slice_attn_softmax_reduce(logits, fx, precision="ieee")
    assert torch.equal(again[0], token_partial) and torch.equal(again[1], norm_partial)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "shape",
    [
        (2, 1013, 8, 64, 64),
        (1, 505, 16, 32, 64),
        (2, 777, 8, 128, 64),
        (1, 1013, 4, 256, 64),
        (1, 301, 8, 256, 32),
        (1, 505, 8, 48, 64),
        (2, 333, 4, 96, 64),
        (1, 419, 4, 240, 48),
    ],
)
def test_softmax_reduce_large_shapes(shape, dtype):
    """Many heads, large and non-power-of-two slice counts: parity and
    determinism must hold."""
    from physicsnemo_ops.cuda import slice_attn_softmax_reduce

    batch, n, heads, slices, dim_head = shape
    gen = torch.Generator().manual_seed(15)
    logits = torch.randn(batch, n, heads, slices, generator=gen).to(dtype).cuda()
    fx = torch.randn(batch, n, heads, dim_head, generator=gen).to(dtype).cuda()
    bias = torch.randn(heads, slices, generator=gen).to(dtype).cuda()
    token_partial, norm_partial, weights = slice_attn_softmax_reduce(
        logits, fx, bias=bias, return_weights=True
    )

    w = torch.softmax(logits.double() + bias.double(), dim=-1)
    ref_token = torch.einsum("bnhs,bnhd->bhsd", w, fx.double())
    assert rel_err(token_partial, ref_token) < HALF_TOL[dtype]
    assert rel_err(norm_partial, w.sum(1)) < HALF_TOL[dtype]
    assert rel_err(weights.double(), w) < HALF_TOL[dtype]

    again = slice_attn_softmax_reduce(logits, fx, bias=bias, return_weights=True)
    assert all(
        torch.equal(a, b)
        for a, b in zip(again, (token_partial, norm_partial, weights), strict=True)
    )


@pytest.mark.gpu
def test_softmax_reduce_fp32_auto_route_large_s(attn_route_env):
    """fp32 with the auto route at S=256 stays within TF32 tolerance."""
    from physicsnemo_ops.cuda import slice_attn_softmax_reduce

    attn_route_env(PNO_ATTN_ROUTE="auto")
    gen = torch.Generator().manual_seed(16)
    logits = torch.randn(1, 999, 4, 256, generator=gen).cuda()
    fx = torch.randn(1, 999, 4, 64, generator=gen).cuda()
    token_partial, norm_partial = slice_attn_softmax_reduce(logits, fx)

    w = torch.softmax(logits.double(), dim=-1)
    assert rel_err(token_partial, torch.einsum("bnhs,bnhd->bhsd", w, fx.double())) < 1e-3
    assert rel_err(norm_partial, w.sum(1)) < 1e-3


@pytest.mark.gpu
def test_softmax_reduce_shard_sum_bf16():
    """Shard partials sum to the full-run partials for bfloat16 too."""
    from physicsnemo_ops.cuda import slice_attn_softmax_reduce

    gen = torch.Generator().manual_seed(15)
    logits = torch.randn(1, 1013, 8, 32, generator=gen).to(torch.bfloat16).cuda()
    fx = torch.randn(1, 1013, 8, 32, generator=gen).to(torch.bfloat16).cuda()
    tok_full, norm_full = slice_attn_softmax_reduce(logits, fx)
    split = 397
    tok_a, norm_a = slice_attn_softmax_reduce(
        logits[:, :split].contiguous(), fx[:, :split].contiguous()
    )
    tok_b, norm_b = slice_attn_softmax_reduce(
        logits[:, split:].contiguous(), fx[:, split:].contiguous()
    )
    torch.testing.assert_close(tok_a + tok_b, tok_full, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(norm_a + norm_b, norm_full, rtol=1e-5, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16])
def test_softmax_reduce_strided_bias_weights(dtype):
    """Strided views into one shared projection buffer, a bias argument, and
    returned weights all work together."""
    from physicsnemo_ops.cuda import slice_attn_softmax_reduce

    batch, n, heads, slices, dim_head = 2, 1013, 8, 32, 32
    hs, hd = heads * slices, heads * dim_head
    gen = torch.Generator().manual_seed(21)
    proj = torch.randn(batch, n, hs + hd, generator=gen).to(dtype).cuda()
    logits = proj[..., :hs].view(batch, n, heads, slices)
    fx = proj[..., hs:].view(batch, n, heads, dim_head)
    bias = torch.randn(heads, slices, generator=gen).to(dtype).cuda()

    tok, norm, w = slice_attn_softmax_reduce(
        logits, fx, bias, return_weights=True, precision="ieee"
    )

    ref_w = torch.softmax(logits.double() + bias.double(), dim=-1)
    ref_tok = torch.einsum("bnhs,bnhd->bhsd", ref_w, fx.double())
    tol = HALF_TOL[dtype]
    assert rel_err(tok, ref_tok) < tol
    assert rel_err(norm, ref_w.sum(1)) < tol
    assert w.shape == logits.shape and w.dtype == dtype
    assert (w.double() - ref_w).abs().max().item() < tol
    # The returned weights are consistent with the partials: w-weighted fx
    # must reproduce them to fp32 rounding.
    recon = torch.einsum("bnhs,bnhd->bhsd", w.double(), fx.double())
    assert rel_err(tok, recon) < 1e-5


@pytest.mark.gpu
@pytest.mark.parametrize("shape", [(1, 1013, 8, 32, 32), (1, 777, 8, 64, 64)])
def test_fp32_tf32_auto_route(shape, attn_route_env):
    """With the auto route, fp32 at tf32 precision has TF32-class error
    (~3e-4) and is deterministic."""
    from physicsnemo_ops.cuda import slice_attn_softmax_reduce

    attn_route_env(PNO_ATTN_ROUTE="auto")
    batch, n, heads, slices, dim_head = shape
    gen = torch.Generator().manual_seed(31)
    logits = torch.randn(batch, n, heads, slices, generator=gen).float().cuda()
    fx = torch.randn(batch, n, heads, dim_head, generator=gen).float().cuda()

    tok, norm = slice_attn_softmax_reduce(logits, fx)
    w = torch.softmax(logits.double(), dim=-1)
    ref_tok = torch.einsum("bnhs,bnhd->bhsd", w, fx.double())
    assert rel_err(tok, ref_tok) < 1.5e-3
    assert rel_err(norm, w.sum(1)) < 1.5e-3
    again = slice_attn_softmax_reduce(logits, fx)
    assert torch.equal(again[0], tok) and torch.equal(again[1], norm)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_head_major_logits_views(dtype):
    """Head-major (B, H, N, S) logits — the natural batched-GEMM output —
    work as strided views with results bitwise-identical to token-major."""
    from physicsnemo_ops.cuda import slice_attn_softmax_reduce

    batch, n, heads, slices, dim_head = 1, 1013, 8, 32, 32
    gen = torch.Generator().manual_seed(32)
    logits_hm = torch.randn(batch, heads, n, slices, generator=gen).to(dtype).cuda()
    fx = torch.randn(batch, n, heads, dim_head, generator=gen).to(dtype).cuda()
    logits_view = logits_hm.permute(0, 2, 1, 3)  # (B, N, H, S) strided
    logits_tm = logits_view.contiguous()

    tok_v, norm_v = slice_attn_softmax_reduce(logits_view, fx)
    tok_c, norm_c = slice_attn_softmax_reduce(logits_tm, fx)
    assert torch.equal(tok_v, tok_c) and torch.equal(norm_v, norm_c)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(1, 8, 64, 64, 3001), (2, 4, 16, 32, 777)])
def test_lse_reduce_matches_oracle(shape, dtype):
    """attn_lse_reduce vs the oracle (odd N included), all dtypes."""
    from physicsnemo_ops.cuda import attn_lse_reduce

    batch, heads, n_q, dim_head, n = shape
    gen = torch.Generator().manual_seed(41)
    q = torch.randn(batch, heads, n_q, dim_head, generator=gen).to(dtype).cuda()
    k = torch.randn(batch, heads, n, dim_head, generator=gen).to(dtype).cuda()
    v = torch.randn(batch, heads, n, dim_head, generator=gen).to(dtype).cuda()

    out, lse = attn_lse_reduce(q, k, v, scale=1.0, return_lse=True)
    ref_out, ref_lse = lse_oracle(q, k, v, 1.0)
    assert out.dtype == dtype and lse.dtype == torch.float32
    assert rel_err(out, ref_out) < LSE_TOL[dtype]
    assert (lse.double() - ref_lse).abs().max().item() < 5e-2

    again = attn_lse_reduce(q, k, v, scale=1.0, return_lse=True)
    assert torch.equal(again[0], out) and torch.equal(again[1], lse)


@pytest.mark.gpu
def test_lse_reduce_strided_and_replicated_views():
    """Token-major k/v views (permuted projections) and expand-replicated q
    give results bitwise-identical to contiguous inputs."""
    from physicsnemo_ops.cuda import attn_lse_reduce

    batch, heads, n_q, dim_head, n = 2, 4, 16, 32, 501
    gen = torch.Generator().manual_seed(42)
    q1 = torch.randn(1, heads, n_q, dim_head, generator=gen).to(torch.bfloat16).cuda()
    k_tm = torch.randn(batch, n, heads, dim_head, generator=gen).to(torch.bfloat16).cuda()
    v_tm = torch.randn(batch, n, heads, dim_head, generator=gen).to(torch.bfloat16).cuda()

    q_rep = q1.expand(batch, -1, -1, -1)  # batch stride 0
    k_view = k_tm.permute(0, 2, 1, 3)  # (B, H, N, D) strided
    v_view = v_tm.permute(0, 2, 1, 3)
    out_v = attn_lse_reduce(q_rep, k_view, v_view, scale=0.5)
    out_c = attn_lse_reduce(q_rep.contiguous(), k_view.contiguous(), v_view.contiguous(), scale=0.5)
    assert torch.equal(out_v, out_c)


@pytest.mark.gpu
def test_lse_reduce_shard_fold():
    """The LSE output lets shards be folded into the full result."""
    from physicsnemo_ops.cuda import attn_lse_reduce

    batch, heads, n_q, dim_head, n = 1, 4, 16, 32, 1013
    gen = torch.Generator().manual_seed(43)
    q = torch.randn(batch, heads, n_q, dim_head, generator=gen).float().cuda()
    k = torch.randn(batch, heads, n, dim_head, generator=gen).float().cuda()
    v = torch.randn(batch, heads, n, dim_head, generator=gen).float().cuda()

    out_full, lse_full = attn_lse_reduce(q, k, v, scale=1.0, return_lse=True)
    split = 397
    o_a, l_a = attn_lse_reduce(
        q,
        k[:, :, :split].contiguous(),
        v[:, :, :split].contiguous(),
        scale=1.0,
        return_lse=True,
    )
    o_b, l_b = attn_lse_reduce(
        q,
        k[:, :, split:].contiguous(),
        v[:, :, split:].contiguous(),
        scale=1.0,
        return_lse=True,
    )
    lse_g = torch.logaddexp(l_a, l_b)
    folded = o_a * torch.exp(l_a - lse_g)[..., None] + o_b * torch.exp(l_b - lse_g)[..., None]
    # Folded and full agree to TF32 tolerance, not bitwise.
    torch.testing.assert_close(folded, out_full, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(lse_g, lse_full, rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
def test_lse_reduce_odd_shapes_and_empty():
    """An odd-extent fp32 shape matches the oracle to 1e-5; N == 0 is defined."""
    from physicsnemo_ops.cuda import attn_lse_reduce

    gen = torch.Generator().manual_seed(44)
    q = torch.randn(1, 2, 12, 24, generator=gen).float().cuda()
    k = torch.randn(1, 2, 333, 24, generator=gen).float().cuda()
    v = torch.randn(1, 2, 333, 24, generator=gen).float().cuda()
    out = attn_lse_reduce(q, k, v, scale=1.0)
    ref_out, _ = lse_oracle(q, k, v, 1.0)
    assert rel_err(out, ref_out) < 1e-5

    out0, lse0 = attn_lse_reduce(q, k[:, :, :0], v[:, :, :0], scale=1.0, return_lse=True)
    assert out0.abs().max().item() == 0.0
    assert torch.isinf(lse0).all() and (lse0 < 0).all()


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(1, 8, 257, 64, 777), (2, 4, 64, 32, 501)])
def test_attn_sdpa_matches_oracle(shape, dtype):
    """General Q x KV SDPA with odd Q and KV counts, all dtypes; bitwise
    deterministic across runs."""
    from physicsnemo_ops.cuda import attn_sdpa

    batch, heads, n_q, dim_head, n = shape
    gen = torch.Generator().manual_seed(61)
    q = torch.randn(batch, heads, n_q, dim_head, generator=gen).to(dtype).cuda()
    k = torch.randn(batch, heads, n, dim_head, generator=gen).to(dtype).cuda()
    v = torch.randn(batch, heads, n, dim_head, generator=gen).to(dtype).cuda()

    out, lse = attn_sdpa(q, k, v, scale=0.25, return_lse=True)
    ref_out, ref_lse = lse_oracle(q, k, v, 0.25)
    assert out.dtype == dtype and lse.dtype == torch.float32
    assert rel_err(out, ref_out) < LSE_TOL[dtype]
    assert (lse.double() - ref_lse).abs().max().item() < 5e-2

    again = attn_sdpa(q, k, v, scale=0.25, return_lse=True)
    assert torch.equal(again[0], out) and torch.equal(again[1], lse)


@pytest.mark.gpu
def test_attn_sdpa_matches_lse_reduce():
    """attn_sdpa and attn_lse_reduce compute the same math; results agree to
    TF32 tolerance."""
    from physicsnemo_ops.cuda import attn_lse_reduce, attn_sdpa

    batch, heads, n_q, dim_head, n = 1, 4, 48, 64, 1201
    gen = torch.Generator().manual_seed(62)
    q = torch.randn(batch, heads, n_q, dim_head, generator=gen).float().cuda()
    k = torch.randn(batch, heads, n, dim_head, generator=gen).float().cuda()
    v = torch.randn(batch, heads, n, dim_head, generator=gen).float().cuda()

    o1, l1 = attn_sdpa(q, k, v, scale=0.125, return_lse=True)
    o2, l2 = attn_lse_reduce(q, k, v, scale=0.125, return_lse=True)
    torch.testing.assert_close(o1, o2, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(l1, l2, rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
def test_attn_sdpa_shard_fold():
    """The LSE output lets KV shards be folded into the full result."""
    from physicsnemo_ops.cuda import attn_sdpa

    batch, heads, n_q, dim_head, n = 1, 2, 96, 32, 1013
    gen = torch.Generator().manual_seed(63)
    q = torch.randn(batch, heads, n_q, dim_head, generator=gen).float().cuda()
    k = torch.randn(batch, heads, n, dim_head, generator=gen).float().cuda()
    v = torch.randn(batch, heads, n, dim_head, generator=gen).float().cuda()

    out_full, lse_full = attn_sdpa(q, k, v, scale=1.0, return_lse=True)
    split = 397
    o_a, l_a = attn_sdpa(
        q, k[:, :, :split].contiguous(), v[:, :, :split].contiguous(), scale=1.0, return_lse=True
    )
    o_b, l_b = attn_sdpa(
        q, k[:, :, split:].contiguous(), v[:, :, split:].contiguous(), scale=1.0, return_lse=True
    )
    lse_g = torch.logaddexp(l_a, l_b)
    folded = o_a * torch.exp(l_a - lse_g)[..., None] + o_b * torch.exp(l_b - lse_g)[..., None]
    torch.testing.assert_close(folded, out_full, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(lse_g, lse_full, rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
def test_attn_sdpa_strided_and_replicated_views():
    """Permuted token-major k/v and expand-replicated q are bitwise
    identical to contiguous inputs."""
    from physicsnemo_ops.cuda import attn_sdpa

    batch, heads, n_q, dim_head, n = 2, 4, 80, 32, 501
    gen = torch.Generator().manual_seed(64)
    q1 = torch.randn(1, heads, n_q, dim_head, generator=gen).to(torch.bfloat16).cuda()
    k_tm = torch.randn(batch, n, heads, dim_head, generator=gen).to(torch.bfloat16).cuda()
    v_tm = torch.randn(batch, n, heads, dim_head, generator=gen).to(torch.bfloat16).cuda()

    q_rep = q1.expand(batch, -1, -1, -1)  # batch stride 0
    k_view = k_tm.permute(0, 2, 1, 3)
    v_view = v_tm.permute(0, 2, 1, 3)
    out_v = attn_sdpa(q_rep, k_view, v_view, scale=0.5)
    out_c = attn_sdpa(q_rep.contiguous(), k_view.contiguous(), v_view.contiguous(), scale=0.5)
    assert torch.equal(out_v, out_c)


@pytest.mark.gpu
def test_attn_sdpa_exact_and_empty(attn_route_env):
    """precision="ieee" gives exact-fp32 results; PNO_ATTN_ROUTE=exact gives
    them under the tf32 default too; Nkv == 0 is defined."""
    from physicsnemo_ops.cuda import attn_sdpa

    gen = torch.Generator().manual_seed(65)
    q = torch.randn(1, 2, 45, 24, generator=gen).float().cuda()
    k = torch.randn(1, 2, 333, 24, generator=gen).float().cuda()
    v = torch.randn(1, 2, 333, 24, generator=gen).float().cuda()
    out = attn_sdpa(q, k, v, scale=1.0, precision="ieee")
    ref_out, _ = lse_oracle(q, k, v, 1.0)
    assert rel_err(out, ref_out) < 1e-5

    attn_route_env(PNO_ATTN_ROUTE="exact")
    q2 = torch.randn(1, 2, 64, 32, generator=gen).float().cuda()
    k2 = torch.randn(1, 2, 500, 32, generator=gen).float().cuda()
    v2 = torch.randn(1, 2, 500, 32, generator=gen).float().cuda()
    out2 = attn_sdpa(q2, k2, v2, scale=1.0)
    ref2, _ = lse_oracle(q2, k2, v2, 1.0)
    assert rel_err(out2, ref2) < 1e-5
    attn_route_env(PNO_ATTN_ROUTE=None)

    out0, lse0 = attn_sdpa(q, k[:, :, :0], v[:, :, :0], scale=1.0, return_lse=True)
    assert out0.abs().max().item() == 0.0
    assert torch.isinf(lse0).all() and (lse0 < 0).all()


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(1, 1013, 8, 64, 64), (2, 777, 4, 32, 16)])
def test_attn_apply_matches_oracle(shape, dtype):
    """attn_apply vs the oracle, all dtypes; repeat calls are identical."""
    from physicsnemo_ops.cuda import attn_apply

    batch, n, heads, n_keys, dim_head = shape
    gen = torch.Generator().manual_seed(51)
    kq = torch.randn(batch, n, heads, dim_head, generator=gen).to(dtype).cuda()
    keys = torch.randn(batch, heads, n_keys, dim_head, generator=gen).to(dtype).cuda()
    values = torch.randn(batch, heads, n_keys, dim_head, generator=gen).to(dtype).cuda()

    out = attn_apply(kq, keys, values, scale=0.25)
    lg = torch.einsum("bnhd,bhsd->bnhs", kq.double(), keys.double()) * 0.25
    w = torch.softmax(lg, dim=-1)
    ref = torch.einsum("bnhs,bhsd->bnhd", w, values.double())
    assert out.dtype == dtype
    assert rel_err(out, ref) < LSE_TOL[dtype]
    assert torch.equal(attn_apply(kq, keys, values, scale=0.25), out)


@pytest.mark.gpu
def test_attn_apply_strided_and_odd_shapes():
    """Strided kq views match contiguous bitwise; an odd fp32 shape matches the
    oracle at the default (TF32-class) precision."""
    from physicsnemo_ops.cuda import attn_apply

    gen = torch.Generator().manual_seed(52)
    # Strided: kq as a slice of a wider buffer.
    wide = torch.randn(1, 501, 8, 64 + 64, generator=gen).to(torch.bfloat16).cuda()
    kq_v = wide[..., :64]
    keys = torch.randn(1, 8, 64, 64, generator=gen).to(torch.bfloat16).cuda()
    values = torch.randn(1, 8, 64, 64, generator=gen).to(torch.bfloat16).cuda()
    assert torch.equal(
        attn_apply(kq_v, keys, values, scale=0.3),
        attn_apply(kq_v.contiguous(), keys, values, scale=0.3),
    )

    kq = torch.randn(1, 333, 2, 24, generator=gen).float().cuda()
    k2 = torch.randn(1, 2, 20, 24, generator=gen).float().cuda()
    v2 = torch.randn(1, 2, 20, 24, generator=gen).float().cuda()
    out = attn_apply(kq, k2, v2, scale=1.0)
    lg = torch.einsum("bnhd,bhsd->bnhs", kq.double(), k2.double())
    ref = torch.einsum("bnhs,bhsd->bnhd", torch.softmax(lg, -1), v2.double())
    # The backend may serve this shape on tensor cores (TF32); the exact
    # precisions are checked in tests/torch/attention/test_precision.py.
    assert rel_err(out, ref) < PRECISION_TOL["tf32"]


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_softmax_reduce_offset_views(dtype):
    """Offset logits and fx stay correct."""
    from physicsnemo_ops.cuda import slice_attn_softmax_reduce
    from support.common import assert_close_nan_aware

    batch, n, heads, slices, dim_head = 1, 777, 4, 16, 16
    gen = torch.Generator().manual_seed(31)
    logits = torch.randn(batch, n, heads, slices, generator=gen).to(dtype).cuda()
    fx = torch.randn(batch, n, heads, dim_head, generator=gen).to(dtype).cuda()
    w = torch.softmax(logits.double(), dim=-1)

    token, norm = slice_attn_softmax_reduce(_offset_view(logits), _offset_view(fx))
    ref_token = torch.einsum("bnhs,bnhd->bhsd", w, fx.double())
    tol = HALF_TOL[dtype]
    assert_close_nan_aware(token, ref_token, atol=tol * ref_token.abs().max().item(), msg="token")
    assert_close_nan_aware(norm, w.sum(1), atol=tol * w.sum(1).abs().max().item(), msg="norm")
    torch.cuda.synchronize()
