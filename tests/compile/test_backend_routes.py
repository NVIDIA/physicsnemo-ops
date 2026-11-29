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


"""With the backend enabled, the compile pass and the epilogue arguments reach it.

The other compile tests compare graphs and values, which pass whichever
implementation ran. These record the dispatch decisions and the backend
launches, so a rewrite that silently fell back to framework math fails here.
"""

from __future__ import annotations

import itertools

import pytest

torch = pytest.importorskip("torch")

from physicsnemo_ops import _backend
from physicsnemo_ops.ops.fused_mlp import backend_serves
from physicsnemo_ops.torch import compiler, fused_mlp
from physicsnemo_ops.torch._spec import dtype_code

pytestmark = [pytest.mark.torch, pytest.mark.gpu]

WIDTHS = (64, 64, 64)
ROWS = 4096


@pytest.fixture(autouse=True)
def needs_the_backend():
    if not _backend.enabled():
        pytest.skip("these tests are about the backend's routes")
    if not backend_serves(dtype_code(torch.float32), list(WIDTHS), False):
        pytest.skip("the backend does not serve this MLP shape")


class Record:
    """Dispatch decisions ``(table, implementation)`` and backend MLP launches."""

    def __init__(self):
        self.routes: list[tuple[str, str]] = []
        self.mlp_launches = 0

    def chosen(self, op: str) -> set[str]:
        return {impl for table, impl in self.routes if table == op}


@pytest.fixture
def record(monkeypatch):
    import sys

    from physicsnemo_ops._core import dispatch

    rec = Record()
    select = dispatch.Dispatch.select

    def recording_select(table, *args, **kwargs):
        impl = select(table, *args, **kwargs)
        rec.routes.append((table.op, impl.name))
        return impl

    monkeypatch.setattr(dispatch.Dispatch, "select", recording_select)
    module = sys.modules["physicsnemo_ops.torch.fused_mlp"]
    launch = module._impl_cuda

    def counting_launch(*args, **kwargs):
        rec.mlp_launches += 1
        return launch(*args, **kwargs)

    monkeypatch.setattr(module, "_impl_cuda", counting_launch)
    return rec


def _mlp():
    layers = []
    for i, (a, b) in enumerate(itertools.pairwise(WIDTHS)):
        layers.append(torch.nn.Linear(a, b))
        if i < len(WIDTHS) - 2:
            layers.append(torch.nn.SiLU())
    return torch.nn.Sequential(*layers).cuda()


def _rewritten(fn, *args):
    """Compile with the rewrites and run the rewritten graph as it is."""
    torch._dynamo.reset()
    backend = compiler.make_backend(compiler.RULES, lambda gm, example_inputs: gm.forward)
    with torch.no_grad():
        return torch.compile(fn, backend=backend)(*args)


def test_fused_mlp_epilogue_arguments_run_on_the_backend(record):
    """``scale`` / ``residual`` add the backend's epilogue after the backend's MLP."""
    m = _mlp()
    ws = [layer.weight.detach() for layer in m if isinstance(layer, torch.nn.Linear)]
    bs = [layer.bias.detach() for layer in m if isinstance(layer, torch.nn.Linear)]
    x = torch.randn(ROWS, WIDTHS[0], device="cuda")
    r = torch.randn(ROWS, WIDTHS[-1], device="cuda")
    plain = fused_mlp(x, ws, bs)
    assert record.mlp_launches == 1 and record.chosen("epilogue") == set()
    out = fused_mlp(x, ws, bs, scale=0.5, residual=r)
    assert record.mlp_launches == 2
    assert record.chosen("fused_mlp") == {"backend"}
    assert record.chosen("epilogue") == {"backend"}
    torch.testing.assert_close(out, plain * 0.5 + r, rtol=2e-3, atol=2e-3)


def test_a_rewritten_mlp_runs_on_the_backend(record):
    m = _mlp()
    x = torch.randn(ROWS, WIDTHS[0], device="cuda")
    out = _rewritten(m, x)
    assert record.mlp_launches >= 1
    assert record.chosen("fused_mlp") == {"backend"}
    torch.testing.assert_close(out, m(x), rtol=2e-3, atol=2e-3)


def test_a_rewritten_epilogue_runs_on_the_backend(record):
    m = _mlp()
    x = torch.randn(ROWS, WIDTHS[0], device="cuda")
    r = torch.randn(ROWS, WIDTHS[-1], device="cuda")

    def f(x, r):
        return m(x) * 0.5 + r

    out = _rewritten(f, x, r)
    assert record.mlp_launches >= 1
    assert record.chosen("fused_mlp") == {"backend"}
    assert record.chosen("epilogue") == {"backend"}
    torch.testing.assert_close(out, f(x, r), rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("rms", [False, True])
def test_a_rewritten_residual_norm_runs_on_the_backend(record, rms):
    norm = (torch.nn.RMSNorm(64) if rms else torch.nn.LayerNorm(64)).cuda()

    def f(x, r):
        h = x + r
        return norm(h), h * 2

    x, r = torch.randn(8, 512, 64, device="cuda"), torch.randn(8, 512, 64, device="cuda")
    out = _rewritten(f, x, r)
    assert record.chosen("layer_norm") == {"backend"}
    torch.testing.assert_close(out[0], f(x, r)[0], rtol=1e-4, atol=1e-4)


def test_a_block_compiled_for_inductor_runs_on_the_backend(record):
    """The registered ``physicsnemo`` backend: rewrites, then Inductor."""

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ln = torch.nn.LayerNorm(WIDTHS[0])
            self.mlp = _mlp()

        def forward(self, x, r):
            return self.mlp(self.ln(x + r))

    m = Block().cuda()
    x = torch.randn(ROWS, WIDTHS[0], device="cuda")
    r = torch.randn(ROWS, WIDTHS[0], device="cuda")
    torch._dynamo.reset()
    with torch.no_grad():
        out = torch.compile(m, backend="physicsnemo")(x, r)
        ref = m(x, r)
    assert record.mlp_launches >= 1
    assert record.chosen("fused_mlp") == {"backend"}
    assert record.chosen("layer_norm") == {"backend"}
    torch.testing.assert_close(out, ref, rtol=2e-3, atol=2e-3)
