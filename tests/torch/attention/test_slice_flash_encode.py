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

"""Slice flash encode: the backend path against the fp32 composite,
determinism, and the fallbacks. Generic op behaviour (reference, grad,
compile, opcheck) is in the conformance suite."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

from physicsnemo_ops import _backend
from physicsnemo_ops.torch import slice_attn_flash_encode
from physicsnemo_ops.torch.attention import slice_flash_encode as sfe

pytestmark = [pytest.mark.gpu, pytest.mark.torch]

GRAD_NAMES = ("d_x_mid", "d_fx_mid", "d_w_slice", "d_bias", "d_inv_tau")
# Relative to the reference's max |value| (bf16 weights and gradients).
FWD_TOL = {"acc": 1e-2, "colsum": 1e-2}
GRAD_TOL = dict(zip(GRAD_NAMES, (2e-2, 2e-2, 1e-2, 1e-2, 1e-2), strict=True))


def _inputs(batch, n, dim, heads=8, slices=256, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def bf16(*shape, scale=1.0):
        t = torch.randn(*shape, generator=gen, device="cuda") * scale
        return t.to(torch.bfloat16).requires_grad_(True)

    params = (
        bf16(batch, n, heads, dim),
        bf16(batch, n, heads, dim),
        bf16(slices, dim, scale=dim**-0.5),
        bf16(slices, scale=0.1),
        torch.linspace(0.5, 2.5, heads, device="cuda").requires_grad_(True),
    )
    d_out = (
        torch.randn(batch, heads, slices, dim, generator=gen, device="cuda"),
        torch.randn(batch, heads, slices, generator=gen, device="cuda"),
    )
    return params, d_out


def _composite(x_mid, fx_mid, w_slice, bias, inv_tau):
    """fp32 torch reference (differentiable)."""
    z = torch.einsum("bnhd,sd->bnhs", x_mid.float(), w_slice.float()) + bias.float()
    p = torch.softmax(z * inv_tau.float()[:, None], dim=-1)
    return torch.einsum("bnhs,bnhd->bhsd", p, fx_mid.float()), p.sum(1)


def _rel(a, ref):
    return ((a.float() - ref.float()).abs().max() / ref.float().abs().max()).item()


def _backend_serves(params):
    """Whether the backend serves the call."""
    plain = [t.detach() for t in params]
    return sfe._backend_supports(*plain) and sfe._backend_serves(plain[0], plain[2])


def _skip_unless_backend(params):
    if not _backend_serves(params):
        pytest.skip("needs a device where the backend serves slice flash encode")


@pytest.mark.parametrize(
    ("batch", "n", "dim"),
    [(1, 1, 56), (1, 129, 56), (2, 1000, 56), (1, 5000, 32), (1, 40000, 56)],
)
def test_matches_composite(batch, n, dim):
    params, d_out = _inputs(batch, n, dim)
    _skip_unless_backend(params)
    out = slice_attn_flash_encode(*params)
    ref = _composite(*params)
    for name, a, r in zip(FWD_TOL, out, ref, strict=True):
        assert _rel(a, r) < FWD_TOL[name], name

    grads = torch.autograd.grad(out, params, d_out)
    ref_grads = torch.autograd.grad(ref, params, d_out)
    for name, g, r in zip(GRAD_NAMES, grads, ref_grads, strict=True):
        assert _rel(g, r) < GRAD_TOL[name], name


def test_lse():
    params, _ = _inputs(2, 300, 56)
    _skip_unless_backend(params)
    x, fx, w, b, inv_tau = (t.detach() for t in params)
    _, _, lse = sfe._flash_encode_op(x, fx, w, b, inv_tau, True)
    logits = (torch.einsum("bnhd,sd->bnhs", x.float(), w.float()) + b.float()) * inv_tau[:, None]
    ref = torch.logsumexp(logits, dim=-1).permute(0, 2, 1)
    assert (lse - ref).abs().max().item() < 1e-3


def test_deterministic():
    params, d_out = _inputs(1, 3000, 56)
    _skip_unless_backend(params)
    runs = []
    for _ in range(2):
        out = slice_attn_flash_encode(*params)
        runs.append(out + torch.autograd.grad(out, params, d_out))
    for a, b in zip(*runs, strict=True):
        assert torch.equal(a, b)


def test_high_precision_false_matches_composite():
    params, d_out = _inputs(1, 2000, 56)
    _skip_unless_backend(params)
    out = slice_attn_flash_encode(*params, high_precision=False)
    grads = torch.autograd.grad(out, params, d_out)
    ref_grads = torch.autograd.grad(_composite(*params), params, d_out)
    for name, g, r in zip(GRAD_NAMES, grads, ref_grads, strict=True):
        assert _rel(g, r) < 2 * GRAD_TOL[name], name


def test_compiled_matches_eager():
    params, d_out = _inputs(1, 3000, 56)
    _skip_unless_backend(params)
    torch._dynamo.reset()
    eager = slice_attn_flash_encode(*params)
    compiled = torch.compile(slice_attn_flash_encode, fullgraph=True)(*params)
    for a, b in zip(compiled, eager, strict=True):
        assert torch.equal(a, b)
    for a, b in zip(
        torch.autograd.grad(compiled, params, d_out),
        torch.autograd.grad(eager, params, d_out),
        strict=True,
    ):
        assert torch.equal(a, b)


def test_other_slice_count_matches_composite():
    """Another slice count still matches the composite reference."""
    params, _ = _inputs(1, 500, 32, slices=64)
    out = slice_attn_flash_encode(*params)
    for a, r in zip(out, _composite(*params), strict=True):
        assert _rel(a, r) < 1e-5


def test_validation():
    """Calls are validated through the op definition."""
    params, _ = _inputs(1, 20, 32, heads=4, slices=16)
    x_mid, fx_mid, w_slice, bias, inv_tau = (t.detach() for t in params)
    with pytest.raises(ValueError, match="of one shape"):
        slice_attn_flash_encode(x_mid, fx_mid[:, :10], w_slice, bias, inv_tau)
    with pytest.raises(ValueError, match=r"w_slice must be \(S, 32\)"):
        slice_attn_flash_encode(x_mid, fx_mid, w_slice, bias[:8], inv_tau)
    with pytest.raises(ValueError, match="inv_tau must have H = 4 elements"):
        slice_attn_flash_encode(x_mid, fx_mid, w_slice, bias, inv_tau[:2])
    with pytest.raises(TypeError, match="must be floating"):
        slice_attn_flash_encode(x_mid.long(), fx_mid, w_slice, bias, inv_tau)
    with pytest.raises(ValueError, match="one device"):
        slice_attn_flash_encode(x_mid, fx_mid, w_slice.cpu(), bias, inv_tau)


def test_backend_without_the_op_falls_back(monkeypatch):
    """A backend without the op is declined; native serves."""
    if not _backend.enabled():
        pytest.skip("needs the backend")
    monkeypatch.setattr(sfe._backend, "module", lambda: types.SimpleNamespace())
    params, _ = _inputs(1, 100, 56)
    plain = [t.detach() for t in params]
    assert not sfe._backend_supports(*plain)
    assert sfe.flash_encode_impls.select(*plain, True).name == "native"
    out = slice_attn_flash_encode(*params)
    assert _rel(out[0], _composite(*params)[0]) < 1e-5
