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

"""attn_na2d against a float64 masked-dense reference, per implementation.

Values and q/k/v gradients under every precision, odd and padded head dims,
rectangular and grid-sized windows, grids off the 8x8 tile, strided qkv
views, chunk boundaries of the native implementation, determinism and
torch.compile. The generic contract (opcheck, gradcheck, vmap, compile
inlining, forcing) is in tests/test_conformance.py.

Error measure: max |got - ref| / max |ref| per tensor. "tf32" rounds every
GEMM operand to TF32 (unit roundoff 2^-11) on the backend; "tf32x3" is
split-TF32; 16-bit is held to its dtype's class against the float64
reference evaluated on the same 16-bit inputs.
"""

import pytest

torch = pytest.importorskip("torch")

from physicsnemo_ops import _backend
from physicsnemo_ops._core.dispatch import IMPL_ENV
from physicsnemo_ops.torch import attn_na2d
from physicsnemo_ops.torch.attention import neighborhood_attention as na_mod

pytestmark = pytest.mark.torch

TOL = {
    "tf32": 1e-2,
    "tf32x3": 5e-6,
    "ieee": 5e-6,
    torch.bfloat16: 1.5e-2,
    torch.float16: 2e-3,
    torch.float64: 1e-6,  # the backend takes a float32 scale
}

# (B, H, W, heads, D, kernel_h, kernel_w)
CASES = [
    (1, 8, 8, 1, 16, 3, 3),
    (2, 13, 17, 3, 32, 5, 7),
    (1, 20, 24, 2, 48, 7, 5),
    (1, 16, 16, 2, 64, 15, 15),
    (1, 11, 9, 2, 44, 11, 9),  # window = grid: dense attention
    (1, 9, 10, 1, 4, 3, 3),
    (1, 12, 14, 2, 20, 5, 3),
    (1, 40, 37, 1, 48, 31, 31),  # the StormScope window
]


def _id(case):
    return "x".join(map(str, case))


@pytest.fixture(params=["backend", "native"])
def impl(request, monkeypatch):
    """Force one implementation of attn_na2d."""
    if request.param == "backend" and not _backend.enabled():
        pytest.skip("backend not installed")
    monkeypatch.setenv(IMPL_ENV, f"attn_na2d={request.param}")
    return request.param


def _skip_if_declined(impl, q, k, v, kh, kw, precision):
    """Skip a forced-backend test on a call the backend reports it does not serve."""
    if impl == "backend" and not na_mod._backend_supports(
        *na_mod._prep_call(q, k, v, (kh, kw), None, precision)
    ):
        pytest.skip("the backend does not serve this call")


def _starts(n: int, k: int) -> torch.Tensor:
    return (torch.arange(n) - k // 2).clamp(0, n - k)


def reference(q, k, v, kh, kw, scale):
    """float64 neighborhood attention via a dense (H*W)^2 window mask."""
    b, h, w, heads, d = q.shape
    ys, xs = _starts(h, kh), _starts(w, kw)
    yy = torch.arange(h)[:, None].expand(h, w).reshape(-1)
    xx = torch.arange(w)[None, :].expand(h, w).reshape(-1)
    row = (yy[None, :] >= ys[yy][:, None]) & (yy[None, :] < ys[yy][:, None] + kh)
    col = (xx[None, :] >= xs[xx][:, None]) & (xx[None, :] < xs[xx][:, None] + kw)
    mask = (row & col).to(q.device)
    qf, kf, vf = (t.reshape(b, h * w, heads, d).transpose(1, 2) for t in (q, k, v))
    logits = (qf @ kf.transpose(-1, -2)) * scale
    logits = logits.masked_fill(~mask, float("-inf"))
    out = logits.softmax(-1) @ vf
    return out.transpose(1, 2).reshape(b, h, w, heads, d)


def _rel(got, want):
    return ((got.double() - want).abs().max() / want.abs().max()).item()


def _inputs(shape, seed=0, dtype=torch.float32, device="cuda"):
    gen = torch.Generator().manual_seed(seed)
    return [
        torch.randn(*shape, generator=gen).to(device, dtype).requires_grad_(True) for _ in range(3)
    ]


def _errors(q, k, v, kh, kw, precision):
    scale = q.shape[-1] ** -0.5
    out = attn_na2d(q, k, v, (kh, kw), precision=precision)
    grad = torch.randn_like(out)
    got = torch.autograd.grad(out, (q, k, v), grad)
    leaves = [t.detach().double().requires_grad_(True) for t in (q, k, v)]
    want_out = reference(*leaves, kh, kw, scale)
    want = torch.autograd.grad(want_out, leaves, grad.double())
    errs = {"out": _rel(out.detach(), want_out.detach())}
    errs.update({f"d{n}": _rel(g, r) for n, g, r in zip("qkv", got, want, strict=True)})
    return errs


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["tf32", "tf32x3", "ieee"])
@pytest.mark.parametrize("case", CASES, ids=_id)
def test_matches_float64(case, precision, impl):
    b, h, w, heads, d, kh, kw = case
    q, k, v = _inputs((b, h, w, heads, d))
    _skip_if_declined(impl, q, k, v, kh, kw, precision)
    errs = _errors(q, k, v, kh, kw, precision)
    assert max(errs.values()) < TOL[precision], errs


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("case", CASES, ids=_id)
def test_16bit_matches_float64(case, dtype, impl):
    b, h, w, heads, d, kh, kw = case
    q, k, v = _inputs((b, h, w, heads, d), dtype=dtype)
    _skip_if_declined(impl, q, k, v, kh, kw, None)
    errs = _errors(q, k, v, kh, kw, None)
    assert max(errs.values()) < TOL[dtype], errs


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("case", CASES[:3] + CASES[4:6], ids=_id)
def test_cpu_matches_float64(case, dtype, impl):
    b, h, w, heads, d, kh, kw = case
    q, k, v = _inputs((b, h, w, heads, d), dtype=dtype, device="cpu")
    errs = _errors(q, k, v, kh, kw, "ieee")
    assert max(errs.values()) < TOL["ieee" if dtype is torch.float32 else dtype], errs


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_declined_calls_fall_back_to_native(device, monkeypatch):
    """Calls the backend reports it does not serve run natively instead of raising."""
    monkeypatch.delenv(IMPL_ENV, raising=False)
    if _backend.enabled():
        monkeypatch.setattr(_backend.module(), "attn_na2d_serves", lambda *a, **kw: False)
    for dtype in (torch.float32, torch.bfloat16):
        q, k, v = _inputs((1, 8, 8, 1, 16), dtype=dtype, device=device)
        args = na_mod._prep_call(q, k, v, 3, None, "tf32x3")
        assert na_mod.attn_na2d_impls.select(*args).name == "native"
        errs = _errors(q, k, v, 3, 3, "tf32x3")
        assert max(errs.values()) < 2e-2, errs


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_native_chunk_boundaries(device, monkeypatch):
    """Query-row chunks of every size agree with one chunk (forward and grads)."""
    monkeypatch.setenv(IMPL_ENV, "attn_na2d=native")
    q, k, v = _inputs((2, 11, 9, 2, 8), dtype=torch.float64, device=device)
    whole = _errors(q, k, v, 5, 3, "ieee")
    for elems in (1, 2 * 2 * 9 * 5 * 9 * 3):  # one row; three rows per chunk
        monkeypatch.setattr(na_mod, "_CHUNK_ELEMS", elems)
        errs = _errors(q, k, v, 5, 3, "ieee")
        assert max(errs.values()) < 1e-12, (elems, errs, whole)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["tf32", "tf32x3"])
def test_fused_qkv_views(precision, impl):
    """q/k/v as strided slices of one (B, H, W, 3, heads, D) projection."""
    gen = torch.Generator().manual_seed(1)
    qkv = torch.randn(2, 18, 21, 3, 4, 48, generator=gen).cuda().requires_grad_(True)
    q, k, v = qkv.unbind(3)
    out = attn_na2d(q, k, v, 7, precision=precision)
    grad = torch.randn_like(out)
    (got,) = torch.autograd.grad(out, qkv, grad)
    leaf = qkv.detach().double().requires_grad_(True)
    want_out = reference(*leaf.unbind(3), 7, 7, 48**-0.5)
    (want,) = torch.autograd.grad(want_out, leaf, grad.double())
    assert _rel(out.detach(), want_out.detach()) < TOL[precision]
    assert _rel(got, want) < TOL[precision]


@pytest.mark.gpu
def test_backend_bitwise_deterministic(monkeypatch):
    if not _backend.enabled():
        pytest.skip("backend not installed")
    monkeypatch.setenv(IMPL_ENV, "attn_na2d=backend")
    q, k, v = _inputs((1, 24, 20, 2, 48), seed=2)
    runs = []
    for _ in range(2):
        out = attn_na2d(q, k, v, 9)
        runs.append((out, *torch.autograd.grad(out, (q, k, v), torch.ones_like(out))))
    for a, b in zip(*runs, strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_native_deterministic_mode(device, monkeypatch, deterministic):
    """Deterministic mode: the native backward repeats bitwise and matches the default sum."""
    import physicsnemo_ops

    monkeypatch.setenv(IMPL_ENV, "attn_na2d=native")
    q, k, v = _inputs((2, 11, 9, 2, 8), seed=5, device=device)
    grad = torch.randn(q.shape, generator=torch.Generator().manual_seed(6)).to(device)

    def grads():
        return torch.autograd.grad(attn_na2d(q, k, v, 5, precision="ieee"), (q, k, v), grad)

    fixed = [grads(), grads()]
    for a, b in zip(*fixed, strict=True):
        assert torch.equal(a, b)
    physicsnemo_ops.use_deterministic_algorithms(False)
    for a, b in zip(fixed[0], grads(), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


@pytest.mark.gpu
def test_compile_fullgraph_training(impl):
    q, k, v = _inputs((1, 16, 16, 2, 32), seed=3)

    def f(q, k, v):
        return attn_na2d(q, k, v, 5, precision="tf32x3").sum()

    torch._dynamo.reset()
    eager = torch.autograd.grad(f(q, k, v), (q, k, v))
    compiled = torch.autograd.grad(torch.compile(f, fullgraph=True)(q, k, v), (q, k, v))
    for a, b in zip(eager, compiled, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_compile_head_dim_declined_at_run_time(device, monkeypatch):
    """A head dim the backend declines only once it sees it still runs, natively."""
    if not _backend.enabled():
        pytest.skip("backend not installed")
    monkeypatch.delenv(IMPL_ENV, raising=False)
    # Some head dim served (asked while tracing), but not this one.
    monkeypatch.setattr(
        _backend.module(), "attn_na2d_serves", lambda dtype, dim_head, *a, **kw: dim_head == 0
    )
    q, k, v = _inputs((1, 9, 10, 2, 16), seed=4, device=device)

    def f(q, k, v):
        return attn_na2d(q, k, v, 3, precision="tf32x3").sum()

    torch._dynamo.reset()
    eager = torch.autograd.grad(f(q, k, v), (q, k, v))
    compiled = torch.autograd.grad(torch.compile(f, fullgraph=True)(q, k, v), (q, k, v))
    for a, b in zip(eager, compiled, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


def test_return_lse():
    q, k, v = _inputs((1, 6, 7, 2, 8), dtype=torch.float64, device="cpu")
    out, lse = attn_na2d(q, k, v, 3, return_lse=True)
    assert lse.shape == (1, 2, 6, 7) and lse.dtype is torch.float32
    assert not lse.requires_grad
    assert out.shape == q.shape


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"kernel_size": 4}, ValueError),
        ({"kernel_size": (3, 17)}, ValueError),
        ({"kernel_size": 3, "precision": "fp8"}, ValueError),
    ],
)
def test_rejects(kwargs, error):
    q, k, v = _inputs((1, 16, 16, 1, 16), device="cpu")
    with pytest.raises(error):
        attn_na2d(q, k, v, **kwargs)


def test_rejects_mismatched_operands():
    q, k, v = _inputs((1, 8, 8, 1, 16), device="cpu")
    with pytest.raises(TypeError):
        attn_na2d(q, k.double(), v, 3)
    with pytest.raises(ValueError):
        attn_na2d(q, k[:, :4], v, 3)
    with pytest.raises(ValueError):
        attn_na2d(q[0], k[0], v[0], 3)
    with pytest.raises(TypeError):
        attn_na2d(*(t.detach().to(torch.int32) for t in (q, k, v)), 3)
