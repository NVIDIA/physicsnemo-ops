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

"""Layer / RMS norm behaviour beyond the conformance spec: argument checks,
the residual stream's gradient, deterministic parameter gradients, and
Inductor fusing the native norm with its neighbours."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from physicsnemo_ops import _backend
from physicsnemo_ops.torch import layer_norm, rms_norm

pytestmark = pytest.mark.torch

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]


def test_rejects_bad_arguments():
    x = torch.randn(4, 8)
    with pytest.raises(ValueError, match="weight"):
        layer_norm(x, torch.randn(7))
    with pytest.raises(TypeError, match="dtype"):
        layer_norm(x, torch.randn(8, dtype=torch.float64))
    with pytest.raises(ValueError, match="residual"):
        layer_norm(x, residual=torch.randn(4, 7))
    with pytest.raises(TypeError, match="floating"):
        layer_norm(torch.ones(4, 8, dtype=torch.int32))
    with pytest.raises(ValueError, match="no bias"):
        from physicsnemo_ops.torch.layer_norm import _norm

        _norm(x, None, torch.randn(8), None, 1e-5, True, False)
    # Both ops validate through their definitions, which name the op.
    with pytest.raises(ValueError, match="rms_norm: weight must have shape"):
        rms_norm(x, torch.randn(7))
    with pytest.raises(TypeError, match="rms_norm: residual dtype"):
        rms_norm(x, residual=x.double())
    with pytest.raises(ValueError, match="layer_norm: x needs a non-empty last axis"):
        layer_norm(torch.randn(4, 0))


def test_definitions_give_the_traced_output_shapes():
    from torch._subclasses.fake_tensor import FakeTensorMode

    from physicsnemo_ops.ops import layer_norm as definition
    from physicsnemo_ops.torch._spec import dtype_code
    from physicsnemo_ops.torch.layer_norm import _layer_norm_op

    assert definition.LAYER_NORM.name == "layer_norm" and definition.RMS_NORM.name == "rms_norm"
    for dtype, residual in ((torch.float32, True), (torch.float64, False), (torch.bfloat16, True)):
        with FakeTensorMode() as mode:
            x = mode.from_tensor(torch.zeros(6, 8, dtype=dtype))
            outs = _layer_norm_op(x, None, None, x if residual else None, 1e-5, False)
        got = tuple((tuple(t.shape), dtype_code(t.dtype)) for t in outs)
        assert got == definition.LAYER_NORM.abstract_eval((6, 8), dtype_code(dtype), residual)


@pytest.mark.parametrize("device", DEVICES)
def test_pre_norm_block_gradients_match_torch(device):
    """A pre-norm residual block: h = x + r feeds both the norm and the next
    residual; gradients reach x and r through both paths."""
    g = torch.Generator().manual_seed(0)
    x, r = (torch.randn(64, 32, generator=g).to(device).requires_grad_() for _ in range(2))
    w = torch.randn(32, generator=g).to(device).requires_grad_()
    out, h = rms_norm(x, w, residual=r, return_residual=True)
    (out.square().sum() + (h * 3).sum()).backward()
    got = [t.grad.clone() for t in (x, r, w)]
    for t in (x, r, w):
        t.grad = None
    hh = x + r
    ref = torch.nn.functional.rms_norm(hh, (32,), w, eps=1e-5)
    (ref.square().sum() + (hh * 3).sum()).backward()
    for a, b in zip(got, (x.grad, r.grad, w.grad), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
def test_parameter_gradients_are_deterministic():
    if not _backend.enabled():
        pytest.skip("determinism is the backend kernels' contract")
    g = torch.Generator().manual_seed(1)
    x = torch.randn(20000, 96, generator=g).cuda().requires_grad_()
    w = torch.randn(96, generator=g).cuda().requires_grad_()
    b = torch.randn(96, generator=g).cuda().requires_grad_()
    go = torch.randn(20000, 96, generator=g).cuda()
    grads = [torch.autograd.grad(layer_norm(x, w, b), (w, b), go) for _ in range(3)]
    for other in grads[1:]:
        assert all(torch.equal(a, b) for a, b in zip(grads[0], other, strict=True))


@pytest.mark.gpu
def test_compile_fuses_residual_norm_and_epilogue():
    """With the native implementation inlined, Inductor fuses the residual
    add, the norm and a following activation into one kernel."""
    from torch._inductor.utils import run_and_get_code

    if _backend.enabled():
        pytest.skip("the backend's opaque op is preferred while it is in use")
    x, r = torch.randn(2, 256, 64, device="cuda"), torch.randn(2, 256, 64, device="cuda")
    w, b = torch.randn(64, device="cuda"), torch.randn(64, device="cuda")

    def f(x, r, w, b):
        out, h = layer_norm(x, w, b, residual=r, return_residual=True)
        return torch.nn.functional.gelu(out), h

    (out, h), code = run_and_get_code(torch.compile(f, fullgraph=True), x, r, w, b)
    ref = f(x, r, w, b)
    torch.testing.assert_close(out, ref[0])
    torch.testing.assert_close(h, ref[1])
    assert "".join(code).count("@triton.jit") == 1
