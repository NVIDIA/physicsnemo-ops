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

"""Torch frontend tests for fused_mlp: parity vs fp64 reference, autograd
(backend + composite), torch.compile, vmap, determinism, CPU, edge shapes
(odd row counts, odd widths, N=0)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from physicsnemo_ops.ops.fused_mlp import Activation, backend_serves
from physicsnemo_ops.torch import fused_mlp
from physicsnemo_ops.torch.fused_mlp import _act, _reference_forward

N = 4103  # odd row count
ACTS = ["silu", "relu", "leaky_relu", "gelu", "gelu_tanh", "sigmoid", "tanh", "identity"]


def _params(widths, dtype, device, bias=True, seed=0, requires_grad=False):
    gen = torch.Generator().manual_seed(seed)
    ws, bs = [], []
    for i in range(len(widths) - 1):
        fan_in = widths[i]
        w = (torch.randn(widths[i + 1], fan_in, generator=gen) * (1.7 / fan_in**0.5)).to(dtype)
        ws.append(w.to(device).requires_grad_(requires_grad))
        if bias:
            b = (torch.randn(widths[i + 1], generator=gen) * 0.1).to(dtype)
            bs.append(b.to(device).requires_grad_(requires_grad))
        else:
            bs.append(None)
    return ws, bs


def _inputs(n, widths, dtype, device, seed=1, requires_grad=False):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, widths[0], generator=gen).to(dtype).to(device)
    return x.requires_grad_(requires_grad)


def _ref64(x, ws, bs, act, last_act):
    ws64 = [w.detach().double() for w in ws]
    bs64 = [b.detach().double() if b is not None else None for b in bs]
    return _reference_forward(
        x.detach().double(),
        ws64,
        bs64,
        int(Activation[act.upper()]) if act != "gelu" else int(Activation.GELU_ERF),
        0.01,
        last_act,
    )


def _relerr(got, ref):
    return ((got.double() - ref).abs().max() / ref.abs().max().clamp_min(1e-30)).item()


def _kink_free_dy(x, ws, bs, code, last_act, dy, margin):
    """Zero dy on rows whose pre-activations sit within `margin` of a kink.

    ReLU-family derivatives are discontinuous: when tf32/bf16 arithmetic
    lands a near-zero pre-activation on the other side of 0 than the fp64
    reference, that row's gradient legitimately differs. Zeroing the
    cotangent on such rows removes them from BOTH sides' gradients.
    """
    h = x.detach().double()
    near = torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
    for l, (w, b) in enumerate(zip(ws, bs, strict=True)):
        z = torch.nn.functional.linear(
            h, w.detach().double(), b.detach().double() if b is not None else None
        )
        if l < len(ws) - 1 or last_act:
            near |= (z.abs() < margin).any(1)
            h = _act(z, code, 0.01)
        else:
            h = z
    dy = dy.clone()
    dy[near] = 0
    return dy


_FWD_TOL = {torch.float32: 2e-3, torch.bfloat16: 3e-2, torch.float16: 1e-2}
_BWD_TOL = {torch.float32: 3e-3, torch.bfloat16: 3e-2, torch.float16: 1.5e-2}


def dtype_code(dtype):
    from physicsnemo_ops.torch import _spec

    return _spec.dtype_code(dtype)


class _noop:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _fp64_grads(x, ws, bs, code, slope, last_act, dy):
    x2 = x.detach().double().requires_grad_(True)
    ws2 = [w.detach().double().requires_grad_(True) for w in ws]
    bs2 = [b.detach().double().requires_grad_(True) if b is not None else None for b in bs]
    _reference_forward(x2, ws2, bs2, code, slope, last_act).backward(dy.double())
    return x2.grad, [w.grad for w in ws2], [b.grad if b is not None else None for b in bs2]


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "widths",
    [(64, 64), (3, 128, 128, 64), (33, 61, 17), (128, 128, 128, 128), (256, 256, 256)],
)
def test_forward_matches_reference(dtype, widths):
    if not backend_serves(dtype_code(dtype), list(widths), False):
        pytest.skip("falls back to eager")
    ws, bs = _params(widths, dtype, "cuda")
    x = _inputs(N, widths, dtype, "cuda")
    y = fused_mlp(x, ws, bs, activation="silu")
    assert y.shape == (N, widths[-1]) and y.dtype == dtype
    assert _relerr(y, _ref64(x, ws, bs, "silu", False)) < _FWD_TOL[dtype]


@pytest.mark.gpu
@pytest.mark.parametrize("act", ACTS)
@pytest.mark.parametrize("last_act", [False, True])
def test_forward_activations(act, last_act):
    widths = (48, 96, 40)
    ws, bs = _params(widths, torch.float32, "cuda")
    x = _inputs(N, widths, torch.float32, "cuda")
    y = fused_mlp(x, ws, bs, activation=act, last_activation=last_act)
    assert _relerr(y, _ref64(x, ws, bs, act, last_act)) < 4e-3  # TF32 class


@pytest.mark.gpu
def test_forward_no_bias_and_leading_dims():
    widths = (16, 32, 8)
    ws, bs = _params(widths, torch.bfloat16, "cuda", bias=False)
    x = torch.randn(7, 11, 13, widths[0], device="cuda").bfloat16()
    y = fused_mlp(x, ws, None, activation="relu")
    assert y.shape == (7, 11, 13, 8)
    ref = _reference_forward(
        x.double(), [w.double() for w in ws], bs, int(Activation.RELU), 0.01, False
    )
    assert _relerr(y, ref) < 3e-2


@pytest.mark.gpu
def test_forward_empty_rows():
    widths = (16, 32)
    ws, bs = _params(widths, torch.float32, "cuda")
    y = fused_mlp(torch.empty(0, 16, device="cuda"), ws, bs)
    assert y.shape == (0, 32)


@pytest.mark.gpu
def test_torch_matches_cuda_frontend():
    from physicsnemo_ops import cuda as cuda_ops

    widths = (40, 64, 24)
    ws, bs = _params(widths, torch.float32, "cuda")
    x = _inputs(N, widths, torch.float32, "cuda")
    y = fused_mlp(x, ws, bs, activation="gelu_tanh")
    y2 = cuda_ops.fused_mlp(x, ws, bs, activation="gelu_tanh")
    assert torch.equal(y, y2)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "widths", [(3, 64, 64, 32), (64, 64, 64, 64), (24, 128, 128, 96), (128, 128)]
)
@pytest.mark.parametrize("act", ["silu", "relu"])
def test_backward_matches_reference(dtype, widths, act):
    from physicsnemo_ops import _backend

    assert not _backend.enabled() or backend_serves(dtype_code(dtype), list(widths), True)
    ws, bs = _params(widths, dtype, "cuda", requires_grad=True)
    x = _inputs(N, widths, dtype, "cuda", requires_grad=True)
    y = fused_mlp(x, ws, bs, activation=act)
    gen = torch.Generator().manual_seed(5)
    dy = torch.randn(y.shape, generator=gen).to(dtype).cuda()
    code = int(Activation.SILU if act == "silu" else Activation.RELU)
    if act == "relu":
        dy = _kink_free_dy(x, ws, bs, code, False, dy, 2e-2 if dtype == torch.float32 else 1e-1)
    y.backward(dy)

    x2 = x.detach().double().requires_grad_(True)
    ws2 = [w.detach().double().requires_grad_(True) for w in ws]
    bs2 = [b.detach().double().requires_grad_(True) for b in bs]
    _reference_forward(x2, ws2, bs2, code, 0.01, False).backward(dy.double())
    tol = _BWD_TOL[dtype]
    assert _relerr(x.grad, x2.grad) < tol
    for w, w2 in zip(ws, ws2, strict=True):
        assert _relerr(w.grad, w2.grad) < tol
    for b, b2 in zip(bs, bs2, strict=True):
        assert _relerr(b.grad, b2.grad) < tol


@pytest.mark.gpu
def test_backward_last_activation_and_no_bias():
    widths = (32, 64, 64)
    ws, _ = _params(widths, torch.bfloat16, "cuda", bias=False, requires_grad=True)
    x = _inputs(N, widths, torch.bfloat16, "cuda", requires_grad=True)
    y = fused_mlp(x, ws, None, activation="gelu_tanh", last_activation=True)
    dy = torch.randn_like(y)
    y.backward(dy)
    x2 = x.detach().double().requires_grad_(True)
    ws2 = [w.detach().double().requires_grad_(True) for w in ws]
    _reference_forward(x2, ws2, [None, None], int(Activation.GELU_TANH), 0.01, True).backward(
        dy.double()
    )
    assert _relerr(x.grad, x2.grad) < 3e-2
    for w, w2 in zip(ws, ws2, strict=True):
        assert _relerr(w.grad, w2.grad) < 3e-2


@pytest.mark.gpu
def test_backward_composite_fallback(monkeypatch):
    """The composite backward route runs plain torch; grads match."""
    monkeypatch.setenv("PNO_FUSED_MLP_BWD", "composite")
    widths = (64, 64, 64)
    ws, bs = _params(widths, torch.float32, "cuda", requires_grad=True)
    x = _inputs(N, widths, torch.float32, "cuda", requires_grad=True)
    y = fused_mlp(x, ws, bs)
    dy = torch.randn_like(y)
    y.backward(dy)
    x2 = x.detach().double().requires_grad_(True)
    ws2 = [w.detach().double().requires_grad_(True) for w in ws]
    bs2 = [b.detach().double().requires_grad_(True) for b in bs]
    _reference_forward(x2, ws2, bs2, int(Activation.SILU), 0.01, False).backward(dy.double())
    assert _relerr(x.grad, x2.grad) < 3e-3
    assert all(_relerr(w.grad, w2.grad) < 3e-3 for w, w2 in zip(ws, ws2, strict=True))


@pytest.mark.gpu
def test_backward_unserved_shape_falls_back():
    """Training at a shape that falls back to plain torch still yields gradients."""
    widths = (256, 256, 256)
    ws, bs = _params(widths, torch.bfloat16, "cuda", requires_grad=True)
    x = _inputs(1000, widths, torch.bfloat16, "cuda", requires_grad=True)
    y = fused_mlp(x, ws, bs)
    y.sum().backward()
    assert x.grad is not None and all(w.grad is not None for w in ws)


@pytest.mark.gpu
def test_backward_deterministic():
    widths = (64, 64, 64)
    ws, bs = _params(widths, torch.bfloat16, "cuda", requires_grad=True)
    x = _inputs(N, widths, torch.bfloat16, "cuda", requires_grad=True)
    grads = []
    for _ in range(2):
        for t in (x, *ws, *bs):
            t.grad = None
        y = fused_mlp(x, ws, bs)
        y.sum().backward()
        grads.append([t.grad.clone() for t in (x, *ws, *bs)])
    for a, b in zip(grads[0], grads[1], strict=True):
        assert torch.equal(a, b)


@pytest.mark.gpu
def test_opcheck():
    from physicsnemo_ops.torch.fused_mlp import _fused_mlp_op

    widths = (32, 64, 32)
    ws, bs = _params(widths, torch.float32, "cuda", requires_grad=True)
    x = _inputs(300, widths, torch.float32, "cuda", requires_grad=True)
    torch.library.opcheck(
        _fused_mlp_op,
        (x, ws, bs, int(Activation.SILU), 0.01, False),
        test_utils=("test_schema", "test_faketensor", "test_aot_dispatch_dynamic"),
    )


def _bitwise_if_backend():
    """Bitwise for the backend; torch math may fuse or batch its GEMMs."""
    from physicsnemo_ops import _backend

    return {"rtol": 0, "atol": 0} if _backend.enabled() else {}


@pytest.mark.gpu
def test_compile_fullgraph():
    widths = (48, 64, 32)
    ws, bs = _params(widths, torch.float32, "cuda")
    x = _inputs(N, widths, torch.float32, "cuda")

    def f(x, w0, w1, b0, b1):
        return fused_mlp(x, [w0, w1], [b0, b1], activation="silu")

    eager = f(x, ws[0], ws[1], bs[0], bs[1])
    compiled = torch.compile(f, fullgraph=True)(x, ws[0], ws[1], bs[0], bs[1])
    torch.testing.assert_close(compiled, eager, **_bitwise_if_backend())


@pytest.mark.gpu
def test_vmap_matches_loop():
    widths = (16, 32, 8)
    ws, bs = _params(widths, torch.float32, "cuda")
    xs = torch.randn(5, 700, 16, device="cuda")
    f = lambda x: fused_mlp(x, ws, bs, activation="relu")
    out = torch.vmap(f)(xs)
    ref = torch.stack([f(x) for x in xs])
    torch.testing.assert_close(out, ref, **_bitwise_if_backend())


@pytest.mark.gpu
def test_exact_route_env_uses_composite(monkeypatch):
    monkeypatch.setenv("PNO_FUSED_MLP_ROUTE", "exact")
    widths = (64, 64)
    ws, bs = _params(widths, torch.float32, "cuda")
    x = _inputs(500, widths, torch.float32, "cuda")
    y = fused_mlp(x, ws, bs)
    with (
        torch.backends.cuda.matmul.flags(allow_tf32=False)
        if hasattr(torch.backends.cuda.matmul, "flags")
        else _noop()
    ):
        ref = _reference_forward(x, ws, bs, int(Activation.SILU), 0.01, False)
    torch.testing.assert_close(y, ref)


# --------------------------------------------------------------- CPU path
@pytest.mark.torch
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("act", ["silu", "gelu", "leaky_relu"])
def test_cpu_forward_and_grads(dtype, act):
    widths = (5, 37, 11)
    ws, bs = _params(widths, dtype, "cpu", requires_grad=True)
    x = _inputs(513, widths, dtype, "cpu", requires_grad=True)
    y = fused_mlp(x, ws, bs, activation=act, last_activation=True)
    assert y.device.type == "cpu"
    assert _relerr(y, _ref64(x, ws, bs, act, True)) < (1e-5 if dtype == torch.float32 else 1e-12)
    dy = torch.randn_like(y)
    y.backward(dy)
    x2 = x.detach().double().requires_grad_(True)
    ws2 = [w.detach().double().requires_grad_(True) for w in ws]
    bs2 = [b.detach().double().requires_grad_(True) for b in bs]
    code = int(Activation.GELU_ERF if act == "gelu" else Activation[act.upper()])
    _reference_forward(x2, ws2, bs2, code, 0.01, True).backward(dy.double())
    tol = 1e-4 if dtype == torch.float32 else 1e-10
    assert _relerr(x.grad, x2.grad) < tol
    assert all(_relerr(w.grad, w2.grad) < tol for w, w2 in zip(ws, ws2, strict=True))


@pytest.mark.torch
def test_cpu_gradcheck_double():
    widths = (4, 6, 3)
    ws, bs = _params(widths, torch.float64, "cpu", requires_grad=True)
    x = _inputs(17, widths, torch.float64, "cpu", requires_grad=True)

    def f(x, w0, w1, b0, b1):
        return fused_mlp(x, [w0, w1], [b0, b1], activation="tanh")

    assert torch.autograd.gradcheck(f, (x, ws[0], ws[1], bs[0], bs[1]))
    assert torch.autograd.gradgradcheck(f, (x, ws[0], ws[1], bs[0], bs[1]))


@pytest.mark.torch
def test_cpu_half_falls_back_to_torch():
    widths = (8, 8)
    ws, bs = _params(widths, torch.bfloat16, "cpu")
    x = _inputs(10, widths, torch.bfloat16, "cpu")
    y = fused_mlp(x, ws, bs)
    assert y.dtype == torch.bfloat16 and y.shape == (10, 8)


@pytest.mark.torch
def test_rejects_bad_layers():
    ws, bs = _params((8, 8, 8, 8, 8), torch.float32, "cpu")
    x = _inputs(4, (8,), torch.float32, "cpu")
    assert fused_mlp(x, ws, bs).shape == (4, 8)  # any depth runs
    with pytest.raises(ValueError, match="at least one layer"):
        fused_mlp(x, [], [])
    with pytest.raises(ValueError):
        fused_mlp(x, ws[:2], bs[:1])
    with pytest.raises(ValueError):
        fused_mlp(x, ws[:1], bs[:1], activation="nope")


@pytest.mark.torch
def test_validates_through_the_definition():
    """Argument errors come from the op definition every frontend shares."""
    from physicsnemo_ops.ops.fused_mlp import FUSED_MLP
    from physicsnemo_ops.torch._spec import spec

    ws, bs = _params((8, 16, 4), torch.float32, "cpu")
    x = _inputs(4, (8,), torch.float32, "cpu")
    with pytest.raises(TypeError, match="biases\\[0\\]"):
        fused_mlp(x, ws, [bs[0].int(), bs[1]])
    with pytest.raises(ValueError, match="weights\\[1\\]"):
        fused_mlp(x, [ws[0], ws[1][:, :8]], bs)
    with pytest.raises(ValueError, match="at least one dimension"):
        fused_mlp(x.sum(), ws, bs)
    # Parameters have x's dtype; only inside autocast does torch convert them.
    with pytest.raises(TypeError, match="weights\\[0\\] dtype"):
        fused_mlp(x.double(), ws, bs)
    specs = ([spec(w) for w in ws], [spec(b) for b in bs], 0, False)
    with pytest.raises(TypeError, match="weights\\[0\\] dtype"):
        FUSED_MLP.validate(spec(x.double()), *specs)
    FUSED_MLP.validate(spec(x.double()), *specs, mixed_dtypes=True)
    assert FUSED_MLP.abstract_eval((2, 4, 8), spec(x).dtype, 4) == ((2, 4, 4), spec(x).dtype)


@pytest.mark.gpu
def test_double_backward_default_path():
    """create_graph=True on the default eager path yields a differentiable gradient."""
    widths = (32, 64, 32)
    ws, bs = _params(widths, torch.float32, "cuda", requires_grad=True)
    x = _inputs(300, widths, torch.float32, "cuda", requires_grad=True)
    (gx,) = torch.autograd.grad(fused_mlp(x, ws, bs).sum(), x, create_graph=True)
    assert gx.requires_grad
    (ggx,) = torch.autograd.grad(gx.pow(2).sum(), x)
    x2 = x.detach().double().requires_grad_(True)
    ws2 = [w.detach().double() for w in ws]
    bs2 = [b.detach().double() for b in bs]
    (gx2,) = torch.autograd.grad(
        _reference_forward(x2, ws2, bs2, int(Activation.SILU), 0.01, False).sum(),
        x2,
        create_graph=True,
    )
    (ggx2,) = torch.autograd.grad(gx2.pow(2).sum(), x2)
    assert _relerr(ggx, ggx2) < 5e-3


@pytest.mark.gpu
def test_offset_view_16bit_input_matches_reference():
    """A contiguous view with an odd storage offset matches the reference."""
    widths = (32, 32)
    ws, bs = _params(widths, torch.bfloat16, "cuda")
    flat = torch.randn(1 + 200 * 32, device="cuda").bfloat16()
    x = flat[1:].view(200, 32)
    y = fused_mlp(x, ws, bs)
    ref = _reference_forward(
        x.double(), [w.double() for w in ws], [b.double() for b in bs], 3, 0.01, False
    )
    assert _relerr(y, ref) < 3e-2


@pytest.mark.gpu
def test_autocast_mixed_dtypes():
    """Inside autocast, bf16 activations with fp32 parameters compute in bf16, as F.linear does."""
    widths = (32, 64, 16)
    ws, bs = _params(widths, torch.float32, "cuda", requires_grad=True)
    x = _inputs(500, widths, torch.bfloat16, "cuda", requires_grad=True)
    with pytest.raises(TypeError, match="dtype"):  # outside autocast dtypes must match
        fused_mlp(x, ws, bs)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = fused_mlp(x, ws, bs)
    assert y.dtype == torch.bfloat16
    y.sum().backward()
    assert all(w.grad is not None and w.grad.dtype == torch.float32 for w in ws)


@pytest.mark.gpu
def test_rejects_zero_layers_and_bad_chain_on_cuda():
    x = torch.randn(8, 16, device="cuda")
    with pytest.raises(ValueError):
        fused_mlp(x, [], [])
    w_bad = [torch.randn(32, 16, device="cuda"), torch.randn(8, 24, device="cuda")]
    with pytest.raises(ValueError):
        fused_mlp(x, w_bad, None)


@pytest.mark.gpu
@pytest.mark.parametrize("widths", [(48, 64, 32), (24, 128, 128, 96)])
def test_compile_training_matches_eager(widths):
    """torch.compile(fullgraph) training runs the custom-op backward; grads equal the
    eager ones bitwise."""
    ws, bs = _params(widths, torch.bfloat16, "cuda", requires_grad=True)
    x = _inputs(N, widths, torch.bfloat16, "cuda", requires_grad=True)
    n_layers = len(ws)

    def f(x, *params):
        w = list(params[:n_layers])
        b = list(params[n_layers:])
        return fused_mlp(x, w, b, activation="silu")

    leaves = (x, *ws, *bs)
    f(*leaves).float().sum().backward()
    eager = [t.grad.clone() for t in leaves]
    for t in leaves:
        t.grad = None
    torch.compile(f, fullgraph=True)(*leaves).float().sum().backward()
    for got, ref in zip(leaves, eager, strict=True):
        assert torch.equal(got.grad, ref)


@pytest.mark.gpu
def test_opcheck_autograd_registration():
    from physicsnemo_ops.torch.fused_mlp import _fused_mlp_op

    widths = (32, 64, 32)
    ws, bs = _params(widths, torch.float32, "cuda", requires_grad=True)
    x = _inputs(300, widths, torch.float32, "cuda", requires_grad=True)
    torch.library.opcheck(
        _fused_mlp_op,
        (x, ws, bs, int(Activation.SILU), 0.01, False),
        test_utils=("test_autograd_registration",),
    )


@pytest.mark.gpu
@pytest.mark.parametrize("widths", [(64, 64, 64), (24, 128, 128, 40)])
@pytest.mark.parametrize("act", ACTS)
def test_backward_all_activations(widths, act):
    """Every activation derivative, at two layer widths."""
    dtype = torch.bfloat16
    slope = 0.3  # leaky_relu: not the default, so a hard-coded slope would fail
    code = int(Activation[act.upper()]) if act != "gelu" else int(Activation.GELU_ERF)
    ws, bs = _params(widths, dtype, "cuda", requires_grad=True)
    x = _inputs(N, widths, dtype, "cuda", requires_grad=True)
    y = fused_mlp(x, ws, bs, activation=act, negative_slope=slope)
    dy = torch.randn(y.shape, generator=torch.Generator().manual_seed(9)).to(dtype).cuda()
    if act in ("relu", "leaky_relu"):
        dy = _kink_free_dy(x, ws, bs, code, False, dy, 1e-1)
    y.backward(dy)
    gx, gws, gbs = _fp64_grads(x, ws, bs, code, slope, False, dy)
    tol = _BWD_TOL[dtype]
    assert _relerr(x.grad, gx) < tol, act
    assert all(_relerr(w.grad, g) < tol for w, g in zip(ws, gws, strict=True)), act
    assert all(_relerr(b.grad, g) < tol for b, g in zip(bs, gbs, strict=True)), act


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_forward_activations_all_dtypes_and_slope(dtype):
    widths = (48, 96, 40)
    ws, bs = _params(widths, dtype, "cuda")
    x = _inputs(N, widths, dtype, "cuda")
    for act in ACTS:
        y = fused_mlp(x, ws, bs, activation=act, negative_slope=0.3, last_activation=True)
        code = int(Activation[act.upper()]) if act != "gelu" else int(Activation.GELU_ERF)
        ref = _reference_forward(
            x.double(), [w.double() for w in ws], [b.double() for b in bs], code, 0.3, True
        )
        # TF32 class: same 4e-3 as test_forward_activations
        tol = 4e-3 if dtype == torch.float32 else _FWD_TOL[dtype]
        assert _relerr(y, ref) < tol, (act, dtype)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_backward_empty_rows(dtype):
    """N=0 training: grads exist, are zero, and carry the parameter dtype."""
    widths = (16, 32, 8)
    ws, bs = _params(widths, dtype, "cuda", requires_grad=True)
    x = torch.empty(0, 16, device="cuda", dtype=dtype, requires_grad=True)
    y = fused_mlp(x, ws, bs)
    assert y.shape == (0, 8)
    y.sum().backward()
    assert x.grad.shape == (0, 16)
    for t in (*ws, *bs):
        assert t.grad is not None and t.grad.dtype == dtype and not t.grad.any()


@pytest.mark.gpu
def test_backward_deterministic_wide_layers():
    widths = (24, 128, 128, 96)
    ws, bs = _params(widths, torch.bfloat16, "cuda", requires_grad=True)
    x = _inputs(N, widths, torch.bfloat16, "cuda", requires_grad=True)
    grads = []
    for _ in range(2):
        for t in (x, *ws, *bs):
            t.grad = None
        fused_mlp(x, ws, bs).sum().backward()
        grads.append([t.grad.clone() for t in (x, *ws, *bs)])
    for a, b in zip(grads[0], grads[1], strict=True):
        assert torch.equal(a, b)


@pytest.mark.gpu
def test_allow_tf32_false_is_exact_fp32():
    widths = (64, 64, 64)
    ws, bs = _params(widths, torch.float32, "cuda")
    x = _inputs(N, widths, torch.float32, "cuda")
    y = fused_mlp(x, ws, bs, allow_tf32=False)
    assert _relerr(y, _ref64(x, ws, bs, "silu", False)) < 1e-5  # true fp32, not tf32


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_torch_matches_cuda_frontend_16bit(dtype):
    from physicsnemo_ops import cuda as cuda_ops

    widths = (40, 64, 24)
    ws, bs = _params(widths, dtype, "cuda")
    x = _inputs(N, widths, dtype, "cuda")
    y = fused_mlp(x, ws, bs, activation="gelu_tanh")
    y2 = cuda_ops.fused_mlp(x, ws, bs, activation="gelu_tanh")
    assert torch.equal(y, y2)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "dtype,widths",
    [(torch.float32, (256, 256, 256)), (torch.bfloat16, (257, 64)), (torch.float32, (64, 300))],
)
def test_forward_unserved_shapes_match_reference(dtype, widths):
    """Shapes the backend does not serve run plain torch and still match the reference."""
    assert not backend_serves(dtype_code(dtype), list(widths), False)
    ws, bs = _params(widths, dtype, "cuda")
    x = _inputs(1000, widths, dtype, "cuda")
    y = fused_mlp(x, ws, bs, activation="silu")
    assert y.dtype == dtype and _relerr(y, _ref64(x, ws, bs, "silu", False)) < _FWD_TOL[dtype]


@pytest.mark.gpu
def test_autocast_fp32_input_computes_in_autocast_dtype():
    """Like F.linear: an fp32 input inside an autocast region yields the autocast dtype."""
    widths = (32, 64, 16)
    ws, bs = _params(widths, torch.float32, "cuda")
    x = _inputs(N, widths, torch.float32, "cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = fused_mlp(x, ws, bs, activation="silu")
        ref = torch.nn.functional.linear(x, ws[0], bs[0])
    assert y.dtype == ref.dtype == torch.bfloat16
    assert _relerr(y, _ref64(x, ws, bs, "silu", False)) < _FWD_TOL[torch.bfloat16]


@pytest.mark.gpu
def test_rejects_bad_bias_dtype():
    widths = (16, 32)
    ws, bs = _params(widths, torch.float32, "cuda")
    x = _inputs(64, widths, torch.float32, "cuda")
    with pytest.raises(TypeError, match="biases\\[0\\]"):
        fused_mlp(x, ws, [bs[0].int()])


@pytest.mark.gpu
@pytest.mark.parametrize("route", ["auto", "exact", "tensor"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_public_routes_meet_their_class(route, dtype, monkeypatch):
    """Each public PNO_FUSED_MLP_ROUTE value is correct at its precision class."""
    from physicsnemo_ops import _backend

    if route == "tensor" and not _backend.enabled():
        pytest.skip("route tensor needs the backend's kernels")
    monkeypatch.setenv("PNO_FUSED_MLP_ROUTE", route)
    widths = (64, 64)
    ws, bs = _params(widths, dtype, "cuda")
    x = _inputs(500, widths, dtype, "cuda")
    y = fused_mlp(x, ws, bs)
    ref = _ref64(x, ws, bs, "silu", False)
    tol = 1e-5 if (route == "exact" and dtype == torch.float32) else _FWD_TOL[dtype]
    assert _relerr(y, ref) < tol


@pytest.mark.gpu
@pytest.mark.parametrize("how", ["route", "allow_tf32"])
def test_exact_is_strict_under_global_tf32(how, monkeypatch):
    """exact / allow_tf32=False stay strict fp32 in forward AND backward even
    when the process enables TF32 GEMMs, and leave the flag as they found it."""
    if how == "route":
        monkeypatch.setenv("PNO_FUSED_MLP_ROUTE", "exact")
    kw = {} if how == "route" else {"allow_tf32": False}
    widths = (256, 256, 256)
    ws, bs = _params(widths, torch.float32, "cuda", requires_grad=True)
    x = _inputs(2000, widths, torch.float32, "cuda", requires_grad=True)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
    y = fused_mlp(x, ws, bs, **kw)
    assert torch.backends.cuda.matmul.allow_tf32 is True
    y.square().sum().backward()
    assert torch.backends.cuda.matmul.allow_tf32 is True
    x64 = x.detach().double().requires_grad_(True)
    ws64 = [w.detach().double().requires_grad_(True) for w in ws]
    bs64 = [b.detach().double().requires_grad_(True) for b in bs]
    y64 = _reference_forward(x64, ws64, bs64, int(Activation.SILU), 0.01, False)
    y64.square().sum().backward()
    # TF32 GEMMs at K=256 are ~1e-3 off; strict fp32 is ~1e-6.
    assert _relerr(y, y64) < 1e-5
    assert _relerr(x.grad, x64.grad) < 1e-5
    for w, w64 in zip(ws, ws64, strict=True):
        assert _relerr(w.grad, w64.grad) < 1e-5


@pytest.mark.gpu
def test_exact_route_without_bias(monkeypatch):
    monkeypatch.setenv("PNO_FUSED_MLP_ROUTE", "exact")
    widths = (32, 32, 8)
    ws, _ = _params(widths, torch.float32, "cuda", requires_grad=True)
    x = _inputs(64, widths, torch.float32, "cuda", requires_grad=True)
    fused_mlp(x, ws, [None, None]).sum().backward()
    assert x.grad is not None and all(w.grad is not None for w in ws)


@pytest.mark.gpu
def test_tensor_route_raises_when_unserved(monkeypatch):
    """tensor never falls back: float64, or fp32 with allow_tf32=False, raise."""
    monkeypatch.setenv("PNO_FUSED_MLP_ROUTE", "tensor")
    # Without the backend the route itself is refused.
    message = "no tensor-core kernel|needs the compiled backend"
    widths = (64, 64)
    ws, bs = _params(widths, torch.float64, "cuda")
    with pytest.raises(ValueError, match=message):
        fused_mlp(_inputs(50, widths, torch.float64, "cuda"), ws, bs)
    ws, bs = _params(widths, torch.float32, "cuda")
    with pytest.raises(ValueError, match=message):
        fused_mlp(_inputs(50, widths, torch.float32, "cuda"), ws, bs, allow_tf32=False)


def test_unsupported_route_value_raises(monkeypatch):
    monkeypatch.setenv("PNO_FUSED_MLP_ROUTE", "fast")
    widths = (16, 16)
    ws, bs = _params(widths, torch.float32, "cpu")
    with pytest.raises(ValueError, match="exact"):
        fused_mlp(_inputs(8, widths, torch.float32, "cpu"), ws, bs)
