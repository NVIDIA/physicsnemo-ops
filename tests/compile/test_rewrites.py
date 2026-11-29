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

"""The ``physicsnemo`` torch.compile backend: which rewrites fire (and which
must not), and that rewritten graphs match eager forward and backward."""

from __future__ import annotations

import itertools
import operator

import pytest

torch = pytest.importorskip("torch")

from physicsnemo_ops.torch import compiler

pytestmark = [pytest.mark.torch]

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]
F = torch.nn.functional


def _rewritten(fn, *args, rules=compiler.RULES, dynamic=None):
    """Compile ``fn`` with the rewrites and an eager inner backend; return the
    output and the rewritten graph's call targets."""
    graphs = []

    def capture(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    out = torch.compile(fn, backend=compiler.make_backend(rules, capture), dynamic=dynamic)(*args)
    targets = [n.target for gm in graphs for n in gm.graph.nodes if n.op == "call_function"]
    return out, targets


def _mlp(widths, act=torch.nn.SiLU, last_act=False):
    layers = []
    for i, (a, b) in enumerate(itertools.pairwise(widths)):
        layers.append(torch.nn.Linear(a, b))
        if i < len(widths) - 2 or last_act:
            layers.append(act())
    return torch.nn.Sequential(*layers)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("act", "name"),
    [
        (torch.nn.SiLU, "silu"),
        (torch.nn.ReLU, "relu"),
        (torch.nn.GELU, "gelu"),
        (torch.nn.Tanh, "tanh"),
    ],
)
def test_mlp_chain_becomes_fused_mlp(device, act, name):
    m = _mlp((16, 32, 32, 8), act, last_act=True).to(device)
    x = torch.randn(3, 50, 16, device=device)
    out, targets = _rewritten(m, x)
    assert targets.count(compiler.pno_fused_mlp) == 1
    assert F.linear not in targets
    torch.testing.assert_close(out, m(x), rtol=2e-3, atol=2e-3)


def test_a_chain_longer_than_the_backend_limit_is_split():
    from physicsnemo_ops.ops.fused_mlp import backend_max_layers

    limit = backend_max_layers()
    if limit is None:
        pytest.skip("without the backend there is no layer limit")
    m = _mlp((8, *([16] * limit), 4))  # one layer more than the limit
    x = torch.randn(20, 8)
    out, targets = _rewritten(m, x)
    assert targets.count(compiler.pno_fused_mlp) == 1
    assert targets.count(F.linear) == 1
    torch.testing.assert_close(out, m(x), rtol=1e-5, atol=1e-5)


def test_shared_intermediate_is_not_fused():
    lin1, lin2 = torch.nn.Linear(8, 8), torch.nn.Linear(8, 8)

    def f(x):
        h = F.silu(lin1(x))
        return lin2(h), h  # h escapes: fusing would hide it

    _, targets = _rewritten(f, torch.randn(4, 8))
    assert compiler.pno_fused_mlp not in targets


def test_mixed_activations_are_not_fused():
    lin = [torch.nn.Linear(8, 8) for _ in range(3)]

    def f(x):
        return lin[2](F.relu(lin[1](F.silu(lin[0](x)))))

    x = torch.randn(4, 8)
    out, targets = _rewritten(f, x)
    # One activation kind per chain: linear-silu-linear fuses, relu-linear stays.
    assert targets == [compiler.pno_fused_mlp, F.relu, F.linear]
    torch.testing.assert_close(out, f(x), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_epilogue_terms_are_absorbed(device):
    m = _mlp((16, 32, 16)).to(device)
    x, r = torch.randn(40, 16, device=device), torch.randn(40, 16, device=device)

    def f(x, r):
        return (m(x) * 0.5 + r).to(torch.float64)

    out, targets = _rewritten(f, x, r)
    assert targets == [compiler.pno_fused_mlp]
    assert out.dtype == torch.float64
    torch.testing.assert_close(out, f(x, r), rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rms", [False, True])
def test_residual_norm_is_fused(device, rms):
    norm = (torch.nn.RMSNorm(24) if rms else torch.nn.LayerNorm(24)).to(device)

    def f(x, r):
        h = x + r
        return norm(h), h * 2

    x, r = torch.randn(2, 30, 24, device=device), torch.randn(2, 30, 24, device=device)
    out, targets = _rewritten(f, x, r)
    assert targets.count(compiler.pno_residual_norm) == 1
    assert F.layer_norm not in targets and F.rms_norm not in targets
    assert operator.add not in targets
    ref = f(x, r)
    torch.testing.assert_close(out[0], ref[0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out[1], ref[1])


def test_norm_over_two_axes_is_left_alone():
    def f(x, r):
        return F.layer_norm(x + r, (5, 6))

    _, targets = _rewritten(f, torch.randn(4, 5, 6), torch.randn(4, 5, 6))
    assert compiler.pno_residual_norm not in targets


def test_broadcast_residual_is_left_alone():
    ln = torch.nn.LayerNorm(6)

    def f(x, r):
        return ln(x + r)

    _, targets = _rewritten(f, torch.randn(4, 6), torch.randn(6))
    assert compiler.pno_residual_norm not in targets


def test_rules_can_be_selected():
    m = _mlp((8, 16, 8))
    _, targets = _rewritten(m, torch.randn(4, 8), rules=("residual_norm",))
    assert compiler.pno_fused_mlp not in targets
    with pytest.raises(ValueError, match="unknown"):
        compiler.make_backend(("nope",))(None, [])


@pytest.mark.parametrize("device", DEVICES)
def test_pre_norm_block_trains_under_inductor(device):
    """End to end through Inductor (the registered backend name), forward
    and backward, static and dynamic shapes."""

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ln = torch.nn.LayerNorm(16)
            self.mlp = _mlp((16, 64, 64, 16))

        def forward(self, x, r):
            h = x + r
            return self.mlp(self.ln(h)) + h

    m = Block().to(device)
    for dynamic, n in ((False, 50), (True, 70)):
        x = torch.randn(2, n, 16, device=device, requires_grad=True)
        r = torch.randn(2, n, 16, device=device)
        torch._dynamo.reset()
        out = torch.compile(m, backend="physicsnemo", dynamic=dynamic)(x, r)
        (gx,) = torch.autograd.grad(out.square().sum(), x)
        ref = m(x, r)
        (rx,) = torch.autograd.grad(ref.square().sum(), x)
        torch.testing.assert_close(out, ref, rtol=2e-3, atol=2e-3)
        torch.testing.assert_close(gx, rx, rtol=5e-3, atol=5e-3)
