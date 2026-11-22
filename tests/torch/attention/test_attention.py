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

"""Torch frontend tests for the attention family: parity, autograd,
torch.compile, vmap, and the CPU path."""

import pytest

torch = pytest.importorskip("torch")

from physicsnemo_ops.torch import attn_apply, attn_lse_reduce, attn_sdpa

B, H, NQ, NKV, S, D = 1, 2, 48, 517, 32, 64
SCALE = 0.125


def _bhnd_inputs(dtype, device, requires_grad=False, gen_seed=7):
    gen = torch.Generator().manual_seed(gen_seed)
    q = torch.randn(B, H, NQ, D, generator=gen).to(dtype).to(device)
    k = torch.randn(B, H, NKV, D, generator=gen).to(dtype).to(device)
    v = torch.randn(B, H, NKV, D, generator=gen).to(dtype).to(device)
    for t in (q, k, v):
        t.requires_grad_(requires_grad)
    return q, k, v


def _apply_inputs(dtype, device, requires_grad=False, gen_seed=8):
    gen = torch.Generator().manual_seed(gen_seed)
    kq = torch.randn(B, NKV, H, D, generator=gen).to(dtype).to(device)
    keys = torch.randn(B, H, S, D, generator=gen).to(dtype).to(device)
    values = torch.randn(B, H, S, D, generator=gen).to(dtype).to(device)
    for t in (kq, keys, values):
        t.requires_grad_(requires_grad)
    return kq, keys, values


def _bhnd_reference(q, k, v, scale):
    logits = torch.einsum("bhsd,bhnd->bhsn", q.double(), k.double()) * scale
    w = torch.softmax(logits, dim=-1)
    return torch.einsum("bhsn,bhnd->bhsd", w, v.double())


def _apply_reference(kq, keys, values, scale):
    logits = torch.einsum("bnhd,bhsd->bnhs", kq.double(), keys.double()) * scale
    w = torch.softmax(logits, dim=-1)
    return torch.einsum("bnhs,bhsd->bnhd", w, values.double())


def _reduce_reference(logits, fx, bias):
    lg = logits.double()
    if bias is not None:
        lg = lg + bias.double()
    w = torch.softmax(lg, dim=-1)
    token = torch.einsum("bnhs,bnhd->bhsd", w, fx.double())
    return token, w.sum(1), w


def _grads(fn, q, k, v, scale, dtype, **kw):
    q = q.detach().to(dtype).clone().requires_grad_(True)
    k = k.detach().to(dtype).clone().requires_grad_(True)
    v = v.detach().to(dtype).clone().requires_grad_(True)
    (fn(q, k, v, scale=scale, **kw).float() ** 2).sum().backward()
    return [g.float() for g in (q.grad, k.grad, v.grad)]


@pytest.fixture
def backend_bwd_spy(monkeypatch):
    """Count backend-backward calls that succeed (a silent fallback to the
    composite backward would otherwise pass the numerics checks)."""
    from physicsnemo_ops import _backend
    from physicsnemo_ops.torch import attention as attn_mod

    if not _backend.enabled():
        pytest.skip("this backward needs the backend")
    monkeypatch.setenv("PNO_ATTN_BWD", "backend")
    orig = attn_mod._backend_sdpa_backward
    calls = []

    def spy(*args, **kwargs):
        res = orig(*args, **kwargs)
        calls.append(args[0].shape)
        return res

    monkeypatch.setattr(attn_mod, "_backend_sdpa_backward", spy)
    return calls


def _compile_tol():
    """Compiled-vs-eager tolerance: bitwise for the opaque backend op only."""
    from physicsnemo_ops import _backend

    return {"rtol": 0, "atol": 0} if _backend.enabled() else {}


def _rel_err(got, ref):
    return ((got.double() - ref).abs().max() / ref.abs().max()).item()


@pytest.fixture
def nan_filled_empty():
    """torch.empty returns NaN-filled memory, so an output the op never
    writes shows up as NaN instead of passing on recycled zeros."""
    prev = torch.are_deterministic_algorithms_enabled()
    prev_fill = torch.utils.deterministic.fill_uninitialized_memory
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = True
    yield
    torch.use_deterministic_algorithms(prev)
    torch.utils.deterministic.fill_uninitialized_memory = prev_fill


@pytest.mark.gpu
@pytest.mark.parametrize("fn", [attn_sdpa, attn_lse_reduce])
def test_torch_bhnd_matches_cuda_frontend(fn):
    """The torch frontend and the generic cuda frontend agree bitwise."""
    from physicsnemo_ops import cuda as cuda_ops

    q, k, v = _bhnd_inputs(torch.float32, "cuda")
    out, lse = fn(q, k, v, scale=SCALE, return_lse=True)
    ref_fn = getattr(cuda_ops, fn.__name__)
    ref_out, ref_lse = ref_fn(q, k, v, scale=SCALE, return_lse=True)
    assert torch.equal(out, ref_out) and torch.equal(lse, ref_lse)


@pytest.mark.gpu
def test_torch_apply_matches_cuda_frontend():
    from physicsnemo_ops import cuda as cuda_ops

    kq, keys, values = _apply_inputs(torch.float32, "cuda")
    out = attn_apply(kq, keys, values, scale=SCALE)
    assert torch.equal(out, cuda_ops.attn_apply(kq, keys, values, scale=SCALE))


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("fn", [attn_sdpa, attn_lse_reduce])
def test_torch_bhnd_grads(fn, dtype):
    """The backward matches autograd through the reference math."""
    q, k, v = _bhnd_inputs(dtype, "cuda", requires_grad=True)
    out = fn(q, k, v, scale=SCALE)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)

    q2, k2, v2 = (t.detach().double().requires_grad_(True) for t in (q, k, v))
    _bhnd_reference(q2, k2, v2, SCALE).backward(grad_out.double())

    tol = 2e-3 if dtype == torch.float32 else 3e-2
    for got, ref in ((q.grad, q2.grad), (k.grad, k2.grad), (v.grad, v2.grad)):
        err = (got.double() - ref).abs().max() / ref.abs().max()
        assert err.item() < tol


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_torch_apply_grads(dtype):
    kq, keys, values = _apply_inputs(dtype, "cuda", requires_grad=True)
    out = attn_apply(kq, keys, values, scale=SCALE)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)

    kq2, k2, v2 = (t.detach().double().requires_grad_(True) for t in (kq, keys, values))
    _apply_reference(kq2, k2, v2, SCALE).backward(grad_out.double())

    tol = 2e-3 if dtype == torch.float32 else 3e-2
    for got, ref in ((kq.grad, kq2.grad), (keys.grad, k2.grad), (values.grad, v2.grad)):
        err = (got.double() - ref).abs().max() / ref.abs().max()
        assert err.item() < tol


@pytest.mark.gpu
@pytest.mark.parametrize("fn", [attn_sdpa, attn_lse_reduce])
def test_torch_bhnd_grads_composite_backward(fn, monkeypatch):
    """PNO_ATTN_BWD=composite forces the composite backward; grads match."""
    monkeypatch.setenv("PNO_ATTN_BWD", "composite")
    q, k, v = _bhnd_inputs(torch.float32, "cuda", requires_grad=True)
    out = fn(q, k, v, scale=SCALE)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)
    q2, k2, v2 = (t.detach().double().requires_grad_(True) for t in (q, k, v))
    _bhnd_reference(q2, k2, v2, SCALE).backward(grad_out.double())
    for got, ref in ((q.grad, q2.grad), (k.grad, k2.grad), (v.grad, v2.grad)):
        assert ((got.double() - ref).abs().max() / ref.abs().max()).item() < 2e-3


@pytest.mark.gpu
def test_torch_attn_compile_fullgraph():
    """All three ops capture into one compiled graph (no breaks)."""

    def f(q, k, v, kq, keys, values):
        a = attn_sdpa(q, k, v, scale=SCALE)
        b = attn_lse_reduce(q, k, v, scale=SCALE)
        c = attn_apply(kq, keys, values, scale=SCALE)
        return a + b, c

    q, k, v = _bhnd_inputs(torch.float32, "cuda")
    kq, keys, values = _apply_inputs(torch.float32, "cuda")
    eager = f(q, k, v, kq, keys, values)
    compiled = torch.compile(f, fullgraph=True)(q, k, v, kq, keys, values)
    # Bitwise for the opaque backend op; the inlined native math may fuse.
    torch.testing.assert_close(compiled[0], eager[0], **_compile_tol())
    torch.testing.assert_close(compiled[1], eager[1], **_compile_tol())


@pytest.mark.gpu
def test_torch_attn_vmap():
    """The vmap rule (batch folded into B) matches a python loop."""
    gen = torch.Generator().manual_seed(9)
    bsz = 3
    q = torch.randn(bsz, B, H, NQ, D, generator=gen).cuda()
    k = torch.randn(bsz, B, H, NKV, D, generator=gen).cuda()
    v = torch.randn(bsz, B, H, NKV, D, generator=gen).cuda()

    def f(qi, ki, vi):
        return attn_sdpa(qi, ki, vi, scale=SCALE)

    out = torch.vmap(f)(q, k, v)
    ref = torch.stack([f(q[i], k[i], v[i]) for i in range(bsz)])
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)

    kq = torch.randn(bsz, B, NKV, H, D, generator=gen).cuda()
    keys = torch.randn(B, H, S, D, generator=gen).cuda()  # unbatched: broadcast
    values = torch.randn(bsz, B, H, S, D, generator=gen).cuda()
    out2 = torch.vmap(lambda a, c: attn_apply(a, keys, c, scale=SCALE))(kq, values)
    ref2 = torch.stack([attn_apply(kq[i], keys, values[i], scale=SCALE) for i in range(bsz)])
    torch.testing.assert_close(out2, ref2, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("fn", [attn_sdpa, attn_lse_reduce])
def test_torch_bhnd_cpu(fn):
    """The CPU path (f64) matches the reference; grads flow on CPU too."""
    q, k, v = _bhnd_inputs(torch.float64, "cpu", requires_grad=True)
    out, _lse = fn(q, k, v, scale=SCALE, return_lse=True)
    ref = _bhnd_reference(q.detach(), k.detach(), v.detach(), SCALE)
    torch.testing.assert_close(out, ref, rtol=1e-10, atol=1e-10)
    out.sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()


def test_torch_apply_cpu():
    kq, keys, values = _apply_inputs(torch.float64, "cpu")
    out = attn_apply(kq, keys, values, scale=SCALE)
    ref = _apply_reference(kq, keys, values, SCALE)
    torch.testing.assert_close(out, ref, rtol=1e-10, atol=1e-10)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_bias", [False, True])
def test_torch_softmax_reduce_matches_oracle(dtype, with_bias):
    from physicsnemo_ops.torch import slice_attn_softmax_reduce

    gen = torch.Generator().manual_seed(21)
    logits = torch.randn(2, 777, 4, 32, generator=gen).to(dtype).cuda()
    fx = torch.randn(2, 777, 4, 64, generator=gen).to(dtype).cuda()
    bias = torch.randn(4, 32, generator=gen).to(dtype).cuda() if with_bias else None

    token, norm, w = slice_attn_softmax_reduce(
        logits, fx, bias, return_weights=True, precision="ieee"
    )
    ref_t, ref_n, ref_w = _reduce_reference(logits, fx, bias)
    tol = 1e-5 if dtype == torch.float32 else 2e-2
    assert (token.double() - ref_t).abs().max() / ref_t.abs().max() < tol
    assert (norm.double() - ref_n).abs().max() / ref_n.abs().max() < tol
    assert (w.double() - ref_w).abs().max() < (1e-6 if dtype == torch.float32 else 5e-3)

    again = slice_attn_softmax_reduce(logits, fx, bias, return_weights=True, precision="ieee")
    assert all(torch.equal(a, b) for a, b in zip(again, (token, norm, w), strict=True))


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_torch_softmax_reduce_grads(dtype):
    """Composite backward matches autograd through the reference math,
    including the downstream normalization and weight reuse the
    PhysicsAttention module performs."""
    from physicsnemo_ops.torch import slice_attn_softmax_reduce

    gen = torch.Generator().manual_seed(22)
    logits = torch.randn(1, 555, 4, 32, generator=gen).to(dtype).cuda()
    fx = torch.randn(1, 555, 4, 64, generator=gen).to(dtype).cuda()
    bias = torch.randn(4, 32, generator=gen).to(dtype).cuda()
    for t in (logits, fx, bias):
        t.requires_grad_(True)

    def pipeline(lg, f, b):
        token, norm, w = slice_attn_softmax_reduce(lg, f, b, return_weights=True)
        slice_token = token / (norm[..., None] + 1e-2)
        out = torch.einsum("bnhs,bhsd->bnhd", w.float(), slice_token)
        return out.square().sum() + slice_token.square().sum()

    pipeline(logits, fx, bias).backward()
    got = (logits.grad.clone(), fx.grad.clone(), bias.grad.clone())

    lg2, fx2, b2 = (t.detach().double().requires_grad_(True) for t in (logits, fx, bias))

    def ref_pipeline(lg, f, b):
        w = torch.softmax(lg + b, dim=-1)
        token = torch.einsum("bnhs,bnhd->bhsd", w, f)
        norm = w.sum(1)
        slice_token = token / (norm[..., None] + 1e-2)
        out = torch.einsum("bnhs,bhsd->bnhd", w, slice_token)
        return out.square().sum() + slice_token.square().sum()

    ref_pipeline(lg2, fx2, b2).backward()
    tol = 5e-3 if dtype == torch.float32 else 5e-2
    for g, r in zip(got, (lg2.grad, fx2.grad, b2.grad), strict=True):
        err = (g.double() - r).abs().max() / r.abs().max().clamp_min(1e-6)
        assert err.item() < tol


@pytest.mark.gpu
def test_torch_softmax_reduce_compile():
    from physicsnemo_ops.torch import slice_attn_softmax_reduce

    gen = torch.Generator().manual_seed(23)
    logits = torch.randn(1, 500, 4, 32, generator=gen).cuda()
    fx = torch.randn(1, 500, 4, 64, generator=gen).cuda()

    def f(lg, f_):
        return slice_attn_softmax_reduce(lg, f_)

    # Compare the op outputs: the compiler may reorder a downstream sum.
    eager = f(logits, fx)
    compiled = torch.compile(f, fullgraph=True)(logits, fx)
    # Bitwise for the opaque backend op; the inlined native math may fuse.
    torch.testing.assert_close(compiled, eager, **_compile_tol())


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_backend_backward_long_axes_match_composite(dtype, monkeypatch):
    """Long token axes: gradients stay finite and are as close to the
    exact-fp32 composite reference as the composite backward in the same
    dtype (torch's TF32 flag is on so both sides are TF32-class in fp32)."""
    torch.manual_seed(0)
    cases = [
        (attn_lse_reduce, (1, 1, 16, 32), (1, 1, 5000, 32)),  # long KV axis
        (attn_sdpa, (1, 1, 5000, 32), (1, 1, 16, 32)),  # long query axis
    ]
    for fn, q_shape, k_shape in cases:
        q = torch.randn(*q_shape, device="cuda")
        k = torch.randn(*k_shape, device="cuda")
        v = torch.randn_like(k)
        monkeypatch.setenv("PNO_ATTN_BWD", "composite")
        ref = _grads(fn, q, k, v, 0.125, torch.float32, precision="ieee")
        saved = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            composite = _grads(fn, q, k, v, 0.125, dtype)
            monkeypatch.setenv("PNO_ATTN_BWD", "backend")
            ours = _grads(fn, q, k, v, 0.125, dtype)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = saved
        for g, c, r in zip(ours, composite, ref, strict=True):
            assert torch.isfinite(g).all()
            err_ours = (g - r).abs().max().item()
            err_composite = (c - r).abs().max().item()
            assert err_ours <= 2 * err_composite + 1e-3 * r.abs().max().item(), (
                fn.__name__,
                err_ours,
                err_composite,
            )


@pytest.mark.gpu
def test_operand_validation_raises():
    q = torch.randn(2, 4, 64, 32, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 4, 128, 32, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(TypeError, match="dtypes must match"):
        attn_sdpa(q, k.float(), k.float(), scale=0.1)
    with pytest.raises(ValueError, match="k and v shapes"):
        attn_lse_reduce(q, k, k[:, :, :64], scale=0.1)
    with pytest.raises(ValueError, match="inconsistent"):
        attn_sdpa(q, k[:, :2], k[:, :2], scale=0.1)  # head count mismatch
    kq = torch.randn(2, 100, 4, 32, device="cuda", dtype=torch.bfloat16)
    keys = torch.randn(2, 4, 16, 32, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="k and v shapes"):
        attn_apply(kq, keys, keys[:, :, :8], scale=0.1)
    with pytest.raises(TypeError, match="dtypes must match"):
        attn_apply(kq, keys.float(), keys.float(), scale=0.1)
    # CPU path validates too.
    with pytest.raises(ValueError, match="k and v shapes"):
        attn_sdpa(q.float().cpu(), k.float().cpu(), k.float().cpu()[:, :, :8], scale=0.1)


@pytest.mark.gpu
def test_backward_with_empty_kv(monkeypatch):
    """N_kv == 0 forward is defined (zeros, lse=-inf); its backward must not fail."""
    monkeypatch.setenv("PNO_ATTN_BWD", "backend")
    q = torch.randn(1, 2, 64, 32, device="cuda", requires_grad=True)
    k = torch.empty(1, 2, 0, 32, device="cuda", requires_grad=True)
    v = torch.empty(1, 2, 0, 32, device="cuda", requires_grad=True)
    out = attn_lse_reduce(q, k, v, scale=0.1)
    out.sum().backward()
    assert torch.all(q.grad == 0) and k.grad.shape == k.shape


@pytest.mark.gpu
def test_strided_k_view_backward_does_not_raise(monkeypatch):
    """A strided k view must backpropagate, not raise."""
    monkeypatch.setenv("PNO_ATTN_BWD", "backend")
    torch.manual_seed(0)
    q = torch.randn(1, 2, 64, 32, device="cuda", requires_grad=True)
    buf = torch.randn(1, 2, 256, 33, device="cuda", requires_grad=True)
    k = buf[..., :32]
    v = torch.randn(1, 2, 256, 32, device="cuda", requires_grad=True)
    out = attn_sdpa(q, k, v, scale=0.1)
    out.square().sum().backward()
    assert torch.isfinite(buf.grad).all() and torch.isfinite(q.grad).all()


@pytest.mark.gpu
def test_lse_output_is_non_differentiable_without_sync():
    q = torch.randn(1, 2, 64, 32, device="cuda", requires_grad=True)
    k = torch.randn(1, 2, 128, 32, device="cuda")
    out, lse = attn_sdpa(q, k, k, scale=0.1, return_lse=True)
    assert not lse.requires_grad
    out.sum().backward()
    assert q.grad is not None


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("dim_head", [8, 16, 24, 40, 48, 56])
def test_sdpa_general_head_dim_tensor(dim_head, dtype, backend_bwd_spy, attn_route_env):
    """16-bit forward on the tensor route and the backend backward match fp64
    math at general head dims and odd token counts."""
    attn_route_env(PNO_ATTN_ROUTE="sdpa=tensor")
    gen = torch.Generator().manual_seed(dim_head)
    q, k, v = (
        torch.randn(B, H, n, dim_head, generator=gen).to(dtype).cuda().requires_grad_(True)
        for n in (37, 133, 133)
    )
    out = attn_sdpa(q, k, v, scale=SCALE)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)

    q2, k2, v2 = (t.detach().double().requires_grad_(True) for t in (q, k, v))
    ref = _bhnd_reference(q2, k2, v2, SCALE)
    ref.backward(grad_out.double())

    assert _rel_err(out.detach(), ref.detach()) < 3e-2
    for got, want in ((q.grad, q2.grad), (k.grad, k2.grad), (v.grad, v2.grad)):
        assert _rel_err(got, want) < 3e-2
    assert len(backend_bwd_spy) == 1


@pytest.mark.gpu
def test_sdpa_tensor_route_rejects_unserved_shape(attn_route_env):
    """Forcing the tensor route on a shape it does not serve raises."""
    attn_route_env(PNO_ATTN_ROUTE="sdpa=tensor")
    q = torch.randn(B, H, 48, 72, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="no tensor-core kernel"):
        attn_sdpa(q, q, q, scale=SCALE)


@pytest.mark.gpu
@pytest.mark.parametrize("n", [64, 65, 71, 100])
def test_backend_backward_odd_query_counts(n, backend_bwd_spy):
    """Several query counts through the backend backward: gradients are finite
    and match fp64 math."""
    gen = torch.Generator().manual_seed(100 + n)
    q = torch.randn(1, 2, n, 40, generator=gen).bfloat16().cuda().requires_grad_(True)
    k, v = (
        torch.randn(1, 2, 128, 40, generator=gen).bfloat16().cuda().requires_grad_(True)
        for _ in range(2)
    )
    grad_out = torch.randn(1, 2, n, 40, generator=gen).bfloat16().cuda()
    attn_sdpa(q, k, v, scale=1.0).backward(grad_out)

    q2, k2, v2 = (t.detach().double().requires_grad_(True) for t in (q, k, v))
    _bhnd_reference(q2, k2, v2, 1.0).backward(grad_out.double())
    for got, want in ((q.grad, q2.grad), (k.grad, k2.grad), (v.grad, v2.grad)):
        assert torch.isfinite(got).all()
        assert _rel_err(got, want) < 3e-2
    assert len(backend_bwd_spy) == 1


@pytest.mark.gpu
@pytest.mark.parametrize(("n_q", "n_kv"), [(5000, 128), (37, 5000)])
def test_backend_backward_bitwise_deterministic_dim40(n_q, n_kv, backend_bwd_spy):
    """Repeated backend backwards at dim_head 40 with odd token counts agree
    bitwise."""
    torch.manual_seed(5)
    args = [torch.randn(1, 2, n, 40, device="cuda").bfloat16() for n in (n_q, n_kv, n_kv)]

    def grads():
        ts = [a.clone().requires_grad_(True) for a in args]
        (attn_sdpa(*ts, scale=1.0).float() ** 2).sum().backward()
        return [t.grad for t in ts]

    first, second = grads(), grads()
    for a, b in zip(first, second, strict=True):
        assert torch.equal(a, b)
    assert len(backend_bwd_spy) == 2


@pytest.mark.gpu
@pytest.mark.parametrize("dim_head", [32, 40])
def test_backend_backward_empty_queries_zero_kv_grads(dim_head, backend_bwd_spy, nan_filled_empty):
    """n_q == 0 through the backend backward: dk/dv are zeros."""
    q = torch.randn(B, H, 0, dim_head, device="cuda").bfloat16().requires_grad_(True)
    k, v = (
        torch.randn(B, H, 32, dim_head, device="cuda").bfloat16().requires_grad_(True)
        for _ in range(2)
    )
    out = attn_sdpa(q, k, v, scale=SCALE)
    out.backward(torch.zeros_like(out))
    assert q.grad.shape == q.shape
    assert torch.equal(k.grad, torch.zeros_like(k))
    assert torch.equal(v.grad, torch.zeros_like(v))
    assert len(backend_bwd_spy) == 1


@pytest.mark.gpu
@pytest.mark.parametrize("fn", [attn_lse_reduce, attn_apply])
def test_flare_empty_queries(fn, nan_filled_empty):
    """n_q == 0 (FLARE latents / tokens): empty forward, zero dk/dv."""
    q_shape = (B, 0, H, 40) if fn is attn_apply else (B, H, 0, 40)
    q = torch.randn(q_shape, device="cuda").bfloat16().requires_grad_(True)
    k, v = (
        torch.randn(B, H, 32, 40, device="cuda").bfloat16().requires_grad_(True) for _ in range(2)
    )
    out = fn(q, k, v, scale=SCALE)
    assert out.shape == q.shape
    out.backward(torch.zeros_like(out))
    assert torch.equal(k.grad, torch.zeros_like(k))
    assert torch.equal(v.grad, torch.zeros_like(v))
