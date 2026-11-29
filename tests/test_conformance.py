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

"""
Implementation conformance: every implementation of every op honours the op's
contract (specs in ``tests/support/conformance_specs.py``).

Parametrized over (op, implementation, device). Each test forces one
implementation with ``PNO_IMPL=<op>=<impl>``; an implementation that declines
a case (``NoImplementation``) is skipped for it, never silently replaced.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from physicsnemo_ops import _backend
from physicsnemo_ops._core.dispatch import IMPL_ENV, NoImplementation
from support.conformance_specs import SPECS, Case, OpSpec

pytestmark = pytest.mark.torch

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]


def _params():
    out = []
    for spec in SPECS:
        for impl in getattr(spec.mod(), spec.impls).names:
            for device in DEVICES:
                dev = device.values[0] if hasattr(device, "values") else device
                marks = device.marks if hasattr(device, "marks") else ()
                out.append(
                    pytest.param(spec, impl, dev, id=f"{spec.label}-{impl}-{dev}", marks=marks)
                )
    return out


PARAMS = _params()


@pytest.fixture
def forced(monkeypatch, request):
    """Force one implementation for the op; skip if it can never run here."""

    def force(spec: OpSpec, impl: str) -> None:
        if impl == _backend.NAME and not _backend.installed():
            pytest.skip("backend not installed")
        monkeypatch.setenv(IMPL_ENV, f"{spec.name}={impl}")

    return force


def _public(spec: OpSpec):
    return spec.call or getattr(spec.mod(), spec.public)


def _supported(spec: OpSpec, cases: list[Case]) -> list[Case]:
    """The cases the forced implementation serves (asked up front, not caught:
    under torch.compile a decline surfaces as a compiler error)."""
    impls = getattr(spec.mod(), spec.impls)
    keep = [c for c in cases if impls.candidates(*spec.prep(*c.args))]
    if not keep:
        pytest.skip("the implementation supports none of the cases")
    return keep


def _run_cases(spec: OpSpec, fn, device: str) -> list[tuple[Case, object]]:
    """Run ``fn`` on every case the forced implementation supports."""
    return [(case, fn(*case.args)) for case in _supported(spec, spec.cases(device))]


@pytest.mark.parametrize(("spec", "impl", "device"), PARAMS)
def test_matches_reference(spec, impl, device, forced):
    forced(spec, impl)
    for case, out in _run_cases(spec, _public(spec), device):
        spec.check(out, spec.reference(*case.args), case)


# One compiled function serves every case (a dtype sweep recompiles per dtype).
_many_recompiles = torch._dynamo.config.patch(recompile_limit=64)


@pytest.mark.parametrize(("spec", "impl", "device"), PARAMS)
@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
@_many_recompiles
def test_compile_matches_reference(spec, impl, device, dynamic, forced):
    forced(spec, impl)
    torch._dynamo.reset()
    compiled = torch.compile(_public(spec), fullgraph=True, dynamic=dynamic)
    for case, out in _run_cases(spec, compiled, device):
        spec.check(out, spec.reference(*case.args), case)


@pytest.mark.parametrize(("spec", "impl", "device"), PARAMS)
@_many_recompiles
def test_compile_inlines_only_inline_impls(spec, impl, device, forced):
    """An ``inline`` implementation is traced through (the compiler sees its
    ops); any other stays one opaque custom-op node."""
    forced(spec, impl)
    graphs = []

    def capture(gm, _example_inputs):
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    fn = torch.compile(_public(spec), backend=capture, fullgraph=True)
    case, _ = _run_cases(spec, fn, device)[0]
    targets = [str(n.target) for g in graphs for n in g.graph.nodes if n.op == "call_function"]
    opaque = any(f"physicsnemo_ops.{spec.name}" in t for t in targets)
    inline = getattr(spec.mod(), spec.impls).get(impl).inline
    assert opaque != inline, f"{case.id}: graph calls {targets}"


@pytest.mark.parametrize(("spec", "impl", "device"), PARAMS)
def test_opcheck(spec, impl, device, forced):
    forced(spec, impl)
    op = getattr(spec.mod(), spec.custom_op)
    for case in _supported(spec, (spec.opcheck_cases or spec.cases)(device)):
        torch.library.opcheck(op, spec.op_args(*case.args))


@pytest.mark.parametrize(("spec", "impl", "device"), PARAMS)
def test_gradients(spec, impl, device, forced):
    if spec.grad_case is None:
        pytest.skip("not differentiable")
    forced(spec, impl)
    args, wrt = spec.grad_case(device)
    (case,) = _supported(spec, [Case("grad", args)])
    args = list(case.args)
    leaves = [args[i].detach().requires_grad_(True) for i in wrt]
    public = _public(spec)

    def fn(*xs):
        call = list(args)
        for i, x in zip(wrt, xs, strict=True):
            call[i] = x
        return public(*call)

    torch.autograd.gradcheck(fn, leaves)
    torch.autograd.gradgradcheck(fn, leaves)
    # Compiled backward agrees with eager.
    torch._dynamo.reset()

    def total(out):
        return sum(o.sum() for o in torch.utils._pytree.tree_leaves(out))

    eager = torch.autograd.grad(total(fn(*leaves)), leaves)
    compiled = torch.compile(fn, fullgraph=True)
    got = torch.autograd.grad(total(compiled(*leaves)), leaves)
    for a, b in zip(got, eager, strict=True):
        # Inductor's vectorized CPU float64 code can drift ~1e-6 relative
        # (seen with softmax at some thread counts); aot_eager is exact.
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(("spec", "impl", "device"), PARAMS)
def test_vmap_matches_loop(spec, impl, device, forced):
    if spec.vmap_cases is None:
        pytest.skip("no vmap rule")
    forced(spec, impl)
    _supported(spec, spec.cases(device))  # skips if the impl serves nothing here
    public = _public(spec)
    for in_dims, args in spec.vmap_cases(device):
        batched = torch.vmap(public, in_dims=in_dims)(*args)
        size = next(a.shape[d] for a, d in zip(args, in_dims, strict=True) if d is not None)
        rows = [
            public(
                *(
                    a.select(d, i) if d is not None else a
                    for a, d in zip(args, in_dims, strict=True)
                )
            )
            for i in range(size)
        ]
        looped = torch.utils._pytree.tree_map(lambda *xs: torch.stack(xs), *rows)
        if spec.vmap_check is None:
            torch.testing.assert_close(batched, looped)
        else:
            spec.vmap_check(batched, looped, args)


@pytest.mark.gpu
@pytest.mark.parametrize("spec", SPECS, ids=[s.label for s in SPECS])
def test_dispatch_never_syncs(spec):
    """``supports`` checks run at trace time: no host sync, no data reads."""
    impls = getattr(spec.mod(), spec.impls)
    for case in spec.cases("cuda"):
        prepped = spec.prep(*case.args)
        torch.cuda.synchronize()
        with torch.cuda.device(0):
            torch.cuda.set_sync_debug_mode("error")
            try:
                impls.candidates(*prepped)
            finally:
                torch.cuda.set_sync_debug_mode("default")


@pytest.mark.parametrize("spec", SPECS, ids=[s.label for s in SPECS])
def test_forcing(spec, monkeypatch):
    impls = getattr(spec.mod(), spec.impls)
    prepped = spec.prep(*spec.cases("cpu")[0].args)
    for name in impls.names:
        monkeypatch.setenv(IMPL_ENV, f"{spec.name}={name}")
        if impls.get(name).supports(*prepped):
            assert impls.select(*prepped).name == name
        else:
            with pytest.raises(NoImplementation, match="forced"):
                impls.select(*prepped)
        monkeypatch.setenv(IMPL_ENV, f"-{name}")
        assert name not in [i.name for i in impls.candidates(*prepped)]
    monkeypatch.setenv(IMPL_ENV, f"{spec.name}=no-such-impl")
    with pytest.raises(NoImplementation, match="no-such-impl"):
        impls.select(*prepped)
