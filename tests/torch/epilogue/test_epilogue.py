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

"""Epilogue parameters on producer ops, and the epilogue op's argument checks
(implementation conformance lives in tests/test_conformance.py)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from physicsnemo_ops.torch import epilogue, fused_mlp

pytestmark = pytest.mark.torch

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]


@pytest.mark.parametrize("device", DEVICES)
def test_fused_mlp_epilogue_matches_unfused(device):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(300, 32, generator=g).to(device)
    ws = [
        torch.randn(64, 32, generator=g).to(device) * 0.2,
        torch.randn(16, 64, generator=g).to(device) * 0.2,
    ]
    res = torch.randn(300, 16, generator=g).to(device)
    y = fused_mlp(x, ws)
    got = fused_mlp(x, ws, scale=0.5, residual=res)
    torch.testing.assert_close(got, y * 0.5 + res)
    cast = fused_mlp(x, ws, out_dtype=torch.float64)
    assert cast.dtype == torch.float64
    torch.testing.assert_close(cast, y.double())


@pytest.mark.parametrize("device", DEVICES)
def test_fused_mlp_epilogue_gradients(device):
    g = torch.Generator().manual_seed(1)
    x = torch.randn(40, 8, generator=g, dtype=torch.float64).to(device).requires_grad_()
    w = (torch.randn(8, 8, generator=g, dtype=torch.float64) * 0.3).to(device).requires_grad_()
    r = torch.randn(40, 8, generator=g, dtype=torch.float64).to(device).requires_grad_()
    torch.autograd.gradcheck(lambda a, b, c: fused_mlp(a, [b], scale=2.0, residual=c), (x, w, r))


def test_rejects_mismatched_terms():
    y = torch.randn(4, 3)
    with pytest.raises(ValueError, match="bias"):
        epilogue(y, bias=torch.randn(4))
    with pytest.raises(TypeError, match="bias dtype"):
        epilogue(y, bias=torch.randn(3, dtype=torch.float64))
    with pytest.raises(ValueError, match="residual"):
        epilogue(y, residual=torch.randn(3, 4))
    with pytest.raises(TypeError, match="residual dtype"):
        epilogue(y, residual=torch.randn(4, 3), out_dtype=torch.float64)
    with pytest.raises(TypeError, match="floating"):
        epilogue(torch.ones(4, 3, dtype=torch.int32))
    with pytest.raises(TypeError, match="floating"):
        epilogue(y, out_dtype=torch.int32)
    with pytest.raises(ValueError, match="at least one dimension"):
        epilogue(y.sum())


def test_validates_through_the_definition():
    from physicsnemo_ops._core.registry import OPS
    from physicsnemo_ops.ops.epilogue import EPILOGUE
    from physicsnemo_ops.torch._spec import dtype_code, spec

    y = torch.randn(4, 3)
    assert OPS["epilogue"] is EPILOGUE
    with pytest.raises(TypeError, match="bias dtype"):
        EPILOGUE.validate(spec(y), spec(y[0].double()), None, dtype_code(y.dtype))
    shape, dtype = EPILOGUE.abstract_eval(tuple(y.shape), dtype_code(torch.bfloat16))
    out = epilogue(y, out_dtype=torch.bfloat16)
    assert tuple(out.shape) == shape and dtype_code(out.dtype) == dtype


@pytest.mark.gpu
def test_compile_fuses_the_native_epilogue_into_one_kernel():
    """Under torch.compile the native epilogue inlines: Inductor emits one
    fused elementwise kernel for bias + gelu + residual + cast."""
    from torch._inductor.utils import run_and_get_code

    from physicsnemo_ops import _backend

    if _backend.enabled():
        pytest.skip("the backend's opaque op is preferred while it is in use")
    y = torch.randn(64, 32, device="cuda")
    b = torch.randn(32, device="cuda")
    r = torch.randn(64, 32, device="cuda", dtype=torch.bfloat16)

    def f(y, b, r):
        return epilogue(y, bias=b, activation="gelu", residual=r, out_dtype=torch.bfloat16)

    out, code = run_and_get_code(torch.compile(f, fullgraph=True), y, b, r)
    torch.testing.assert_close(out, f(y, b, r))
    assert "".join(code).count("@triton.jit") == 1
