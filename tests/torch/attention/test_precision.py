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

"""Attention-family precision policy and routing (torch): per-precision
accuracy classes against fp64, the tf32 default (independent of torch's TF32
flags), the allow_tf32 alias, the PNO_ATTN_ROUTE values, and no global-flag
mutation in the backwards."""

import os
import subprocess
import sys

import numpy as np
import pytest

from support.common import PRECISION_TOL, assert_precision_class, rel_max_err

torch = pytest.importorskip("torch")

from physicsnemo_ops import _backend

# Native GEMMs follow torch's TF32 flag at precision "tf32" (only "ieee" is
# enforced); the flag-independent TF32 contract is the backend's.
backend_tf32 = pytest.mark.skipif(not _backend.enabled(), reason="TF32 kernels are the backend's")

SCALE = 0.125
FP32_PRECISIONS = ["ieee", "tf32x3", "tf32"]


def _run_python(code: str, **env) -> subprocess.CompletedProcess:
    full_env = {k: v for k, v in os.environ.items() if not k.startswith("PNO_")}
    full_env.update(env)
    return subprocess.run(
        [sys.executable, "-c", code],
        env=full_env,
        capture_output=True,
        text=True,
        timeout=300,
        check=True,
    )


# ---------------------------------------------------------------------------
# Torch: per-op fp32 accuracy classes.
# ---------------------------------------------------------------------------


def _randn(gen, *shape):
    return torch.randn(*shape, generator=gen).float().cuda()


def _inputs(op, seed=0):
    gen = torch.Generator().manual_seed(seed)
    if op in ("sdpa", "lse_reduce"):
        n_q = 48 if op == "sdpa" else 32
        return (_randn(gen, 1, 2, n_q, 64), _randn(gen, 1, 2, 400, 64), _randn(gen, 1, 2, 400, 64))
    if op == "apply":
        return (_randn(gen, 1, 400, 2, 64), _randn(gen, 1, 2, 32, 64), _randn(gen, 1, 2, 32, 64))
    if op == "slice_reduce":
        return (_randn(gen, 1, 1000, 4, 32), _randn(gen, 1, 1000, 4, 64))
    raise ValueError(op)


def _call(op, args, **kw):
    import physicsnemo_ops.torch as pt

    if op == "sdpa":
        return pt.attn_sdpa(*args, scale=SCALE, **kw)
    if op == "lse_reduce":
        return pt.attn_lse_reduce(*args, scale=SCALE, **kw)
    if op == "apply":
        return pt.attn_apply(*args, scale=SCALE, **kw)
    if op == "slice_reduce":
        return pt.slice_attn_softmax_reduce(*args, **kw)[0]
    raise ValueError(op)


def _reference(op, args):
    a = [t.double() for t in args]
    if op in ("sdpa", "lse_reduce"):
        w = torch.softmax(torch.einsum("bhsd,bhnd->bhsn", a[0], a[1]) * SCALE, -1)
        return torch.einsum("bhsn,bhnd->bhsd", w, a[2])
    if op == "apply":
        w = torch.softmax(torch.einsum("bnhd,bhsd->bnhs", a[0], a[1]) * SCALE, -1)
        return torch.einsum("bnhs,bhsd->bnhd", w, a[2])
    if op == "slice_reduce":
        return torch.einsum("bnhs,bnhd->bhsd", torch.softmax(a[0], -1), a[1])
    raise ValueError(op)


OPS = ["sdpa", "lse_reduce", "apply", "slice_reduce"]
GRAD_OPS = ["sdpa", "lse_reduce", "apply", "slice_reduce"]


class _Tf32Flag:
    """Set torch's legacy TF32 matmul flag for a block and restore it."""

    def __init__(self, on: bool):
        self.on = on

    def __enter__(self):
        self.saved = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = self.on

    def __exit__(self, *exc):
        torch.backends.cuda.matmul.allow_tf32 = self.saved
        return False


def _grads(op, args, **kw):
    leaves = [t.detach().clone().requires_grad_(True) for t in args]
    out = _call(op, leaves, **kw)
    gen = torch.Generator().manual_seed(99)
    cot = torch.randn(out.shape, generator=gen, dtype=torch.float64).to(out.device)
    (out.double() * cot).sum().backward()
    return [t.grad for t in leaves], cot


def _reference_grads(op, args, cot):
    leaves = [t.detach().double().requires_grad_(True) for t in args]
    (_reference(op, leaves) * cot).sum().backward()
    return [t.grad for t in leaves]


@pytest.mark.gpu
@pytest.mark.parametrize("precision", FP32_PRECISIONS)
@pytest.mark.parametrize("op", OPS)
def test_torch_fp32_forward_precision_class(op, precision):
    """Each fp32 precision lands in its class vs fp64; tf32 really ran TF32."""
    args = _inputs(op)
    out = _call(op, args, precision=precision)
    assert_precision_class(out, _reference(op, args), precision, msg=f"{op}/{precision}")
    if precision == "tf32" and _backend.enabled():
        assert not torch.equal(out, _call(op, args, precision="ieee"))


@pytest.mark.gpu
@pytest.mark.parametrize("global_tf32", [False, True])
@pytest.mark.parametrize("precision", ["ieee", "tf32"])
@pytest.mark.parametrize("op", GRAD_OPS)
def test_torch_fp32_backward_precision_class(op, precision, global_tf32):
    """Backwards honor the per-call precision whatever torch's global TF32
    flag says."""
    args = _inputs(op)
    with _Tf32Flag(global_tf32):
        got, cot = _grads(op, args, precision=precision)
    ref = _reference_grads(op, args, cot)
    for i, (g, r) in enumerate(zip(got, ref, strict=True)):
        assert_precision_class(g, r, precision, msg=f"{op} grad[{i}]")


@pytest.mark.gpu
@pytest.mark.parametrize("op", ["apply", "slice_reduce"])
def test_bwd_exact_route_makes_the_backward_ieee(op, attn_route_env):
    """<op>_bwd=exact alone (forward at its tf32 default) runs an ieee-class
    backward."""
    attn_route_env(PNO_ATTN_ROUTE=f"{op}_bwd=exact")
    args = _inputs(op)
    got, cot = _grads(op, args)
    ref = _reference_grads(op, args, cot)
    for i, (g, r) in enumerate(zip(got, ref, strict=True)):
        assert_precision_class(g, r, "ieee", msg=f"{op} grad[{i}]")


@pytest.mark.gpu
@pytest.mark.parametrize("op", ["sdpa", "lse_reduce"])
def test_bwd_exact_route_runs_the_composite_at_ieee(op, attn_route_env, monkeypatch):
    """<op>_bwd=exact runs the composite backward at ieee for sdpa / lse_reduce."""
    import physicsnemo_ops.torch.attention as ta

    seen = []
    orig = ta._sdpa_chunked_backward

    def spy(*a, **kw):
        seen.append(a[-1] if len(a) == 8 else kw.get("precision"))
        return orig(*a, **kw)

    monkeypatch.setattr(ta, "_sdpa_chunked_backward", spy)
    attn_route_env(PNO_ATTN_ROUTE=f"{op}_bwd=exact")
    _grads(op, _inputs(op))
    assert seen == ["ieee"]


@pytest.mark.gpu
@pytest.mark.parametrize("op", GRAD_OPS)
def test_bwd_tensor_route_refuses_exact_precision(op, attn_route_env):
    """<op>_bwd=tensor never falls back to a composite: an fp32 backward at
    precision ieee raises."""
    attn_route_env(PNO_ATTN_ROUTE=f"{op}_bwd=tensor")
    with pytest.raises(ValueError, match="route 'tensor'"):
        _grads(op, _inputs(op), precision="ieee")


@pytest.mark.gpu
@backend_tf32
@pytest.mark.parametrize("op", OPS)
def test_torch_default_is_tf32_regardless_of_flag(op):
    """precision=None runs tf32 whatever torch's TF32 matmul flag says."""
    args = _inputs(op)
    tf32 = _call(op, args, precision="tf32")
    for flag in (False, True):
        with _Tf32Flag(flag):
            assert torch.equal(_call(op, args), tf32), f"flag={flag}"
            assert torch.equal(_call(op, args, precision=None, allow_tf32=None), tf32)


@pytest.mark.gpu
@backend_tf32
@pytest.mark.parametrize("global_tf32", [False, True])
def test_torch_sdpa_default_backward_is_tf32(global_tf32, monkeypatch):
    """fp32 attn_sdpa at the default precision runs its backward at tf32,
    whatever torch's flag says."""
    import physicsnemo_ops.torch.attention as ta

    seen = []
    orig = ta._backend_sdpa_backward

    def spy(*a, **kw):
        seen.append(a[-1] if len(a) > 7 else kw.get("precision"))
        return orig(*a, **kw)

    monkeypatch.setattr(ta, "_backend_sdpa_backward", spy)
    args = _inputs("sdpa")
    with _Tf32Flag(global_tf32):
        default, _ = _grads("sdpa", args)
        explicit, _ = _grads("sdpa", args, precision="tf32")
    assert seen == ["tf32", "tf32"]
    for a, b in zip(default, explicit, strict=True):
        assert torch.equal(a, b)


@pytest.mark.gpu
def test_torch_default_ignores_fp32_precision_api():
    """The torch >= 2.9 fp32_precision API (global or per-backend) does not
    move the default either. Runs in a subprocess: mixing it with the legacy
    flag in-process makes torch's legacy getters raise."""
    if not hasattr(torch.backends, "fp32_precision"):
        pytest.skip("torch without the fp32_precision API")
    code = (
        "import torch\n"
        "from physicsnemo_ops.torch import attn_sdpa\n"
        "g = torch.Generator().manual_seed(0)\n"
        "q, k, v = (torch.randn(1, 2, 48, 64, generator=g).cuda() for _ in range(3))\n"
        "tf32 = attn_sdpa(q, k, v, precision='tf32')\n"
        "torch.backends.cuda.matmul.fp32_precision = 'ieee'\n"
        "a = torch.equal(attn_sdpa(q, k, v), tf32)\n"
        "torch.backends.cuda.matmul.fp32_precision = 'tf32'\n"
        "b = torch.equal(attn_sdpa(q, k, v), tf32)\n"
        "torch.backends.cuda.matmul.fp32_precision = 'none'\n"
        "torch.backends.fp32_precision = 'ieee'\n"
        "c = torch.equal(attn_sdpa(q, k, v), tf32)\n"
        "print(a, b, c)\n"
    )
    res = _run_python(code)
    assert res.stdout.split() == ["True", "True", "True"]


@pytest.mark.gpu
@pytest.mark.parametrize("op", OPS)
def test_allow_tf32_alias_and_conflicts(op):
    args = _inputs(op)
    assert torch.equal(_call(op, args, allow_tf32=True), _call(op, args, precision="tf32"))
    assert torch.equal(_call(op, args, allow_tf32=False), _call(op, args, precision="ieee"))
    assert torch.equal(
        _call(op, args, precision="tf32", allow_tf32=True), _call(op, args, precision="tf32")
    )
    with pytest.raises(ValueError, match="conflicts with allow_tf32"):
        _call(op, args, precision="tf32", allow_tf32=False)
    with pytest.raises(ValueError, match="precision must be one of"):
        _call(op, args, precision="fp32")


@pytest.mark.gpu
@pytest.mark.parametrize("global_tf32", [False, True])
def test_torch_backward_never_mutates_global_flags(global_tf32, monkeypatch):
    """No TF32 setter runs during forward/backward (spied), and the flag reads
    the same before and after — for every precision and op."""
    calls = []
    for name in (
        "_set_cublas_allow_tf32",
        "_set_fp32_precision_setter",
        "_set_float32_matmul_precision",
    ):
        if hasattr(torch._C, name):
            orig = getattr(torch._C, name)

            def spy(*a, _orig=orig, _name=name):
                calls.append(_name)
                return _orig(*a)

            monkeypatch.setattr(torch._C, name, spy)
    with _Tf32Flag(global_tf32):
        calls.clear()
        before = torch.backends.cuda.matmul.allow_tf32
        for op in GRAD_OPS:
            for precision in ("ieee", "tf32", None):
                _grads(op, _inputs(op), precision=precision)
        assert torch.backends.cuda.matmul.allow_tf32 == before
        assert calls == []


@pytest.mark.gpu
def test_torch_compile_bakes_resolved_precision():
    """Under torch.compile the default resolves at trace time; explicit
    precisions compile to the same results as eager."""
    from physicsnemo_ops.torch import attn_sdpa

    q, k, v = _inputs("sdpa")
    # Bitwise for the opaque backend op; the inlined native math may fuse.
    same = torch.equal if _backend.enabled() else torch.testing.assert_close
    fn = torch.compile(lambda a, b, c: attn_sdpa(a, b, c), fullgraph=True)
    assert same(fn(q, k, v), attn_sdpa(q, k, v, precision="tf32")) in (True, None)
    for precision in ("ieee", "tf32"):
        fn = torch.compile(
            lambda a, b, c, p=precision: attn_sdpa(a, b, c, precision=p), fullgraph=True
        )
        assert same(fn(q, k, v), attn_sdpa(q, k, v, precision=precision)) in (True, None)


@pytest.mark.gpu
@pytest.mark.parametrize("route", ["auto", "exact", "tensor"])
@pytest.mark.parametrize("op", OPS)
def test_public_routes_meet_their_class(route, op, attn_route_env):
    """Every public PNO_ATTN_ROUTE value meets its fp32 class at the default
    precision: exact the ieee class, auto / tensor the TF32 class."""
    attn_route_env(PNO_ATTN_ROUTE=f"{op}={route}")
    args = _inputs(op)
    out = _call(op, args)
    ref = _reference(op, args)
    assert_precision_class(out, ref, "ieee" if route == "exact" else "tf32", msg=route)


@pytest.mark.gpu
def test_tensor_route_refuses_exact_precision(attn_route_env):
    """tensor never downgrades: fp32 ieee raises; tf32 meets the TF32 class."""
    from physicsnemo_ops.torch import attn_sdpa

    q, k, v = _inputs("sdpa")
    attn_route_env(PNO_ATTN_ROUTE="sdpa=tensor")
    with pytest.raises(ValueError, match="route 'tensor'"):
        attn_sdpa(q, k, v, precision="ieee")
    tensor = attn_sdpa(q, k, v, precision="tf32")
    attn_route_env(PNO_ATTN_ROUTE=None)
    auto = attn_sdpa(q, k, v, precision="tf32")
    ref = _reference("sdpa", (q, k, v))
    for out in (tensor, auto):
        assert_precision_class(out, ref, "tf32")


@pytest.mark.gpu
def test_exact_route_and_env_precision_override(attn_route_env):
    """sdpa=exact runs the exact path even for tf32 calls; a bare exact
    moves every op's DEFAULT precision to ieee (beating the tf32 default)."""
    from physicsnemo_ops.torch import attn_sdpa, slice_attn_softmax_reduce

    q, k, v = _inputs("sdpa")
    ieee = attn_sdpa(q, k, v, precision="ieee")
    attn_route_env(PNO_ATTN_ROUTE="sdpa=exact")
    assert torch.equal(attn_sdpa(q, k, v, precision="tf32"), ieee)
    lg, fx = _inputs("slice_reduce")
    tf32_route_default = slice_attn_softmax_reduce(lg, fx)[0]
    attn_route_env(PNO_ATTN_ROUTE="exact")
    exact_default = slice_attn_softmax_reduce(lg, fx)[0]
    sdpa_exact_default = attn_sdpa(q, k, v)
    explicit_tf32 = slice_attn_softmax_reduce(lg, fx, precision="tf32")[0]
    attn_route_env(PNO_ATTN_ROUTE=None)
    tf32 = slice_attn_softmax_reduce(lg, fx, precision="tf32")[0]
    assert torch.equal(tf32_route_default, tf32)
    assert torch.equal(exact_default, slice_attn_softmax_reduce(lg, fx, precision="ieee")[0])
    assert torch.equal(sdpa_exact_default, ieee)
    # exact route: the explicit tf32 call still runs the exact path.
    assert torch.equal(explicit_tf32, exact_default)


def test_precision_table_is_ordered():
    """The shared tolerance table ranks the classes as documented."""
    assert PRECISION_TOL["ieee"] == PRECISION_TOL["tf32x3"] < PRECISION_TOL["tf32"]
    assert PRECISION_TOL["tf32"] < PRECISION_TOL["bf16"]
    assert rel_max_err(np.ones(3), np.ones(3)) == 0.0
