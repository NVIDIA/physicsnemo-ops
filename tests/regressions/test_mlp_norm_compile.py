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

"""Regression tests for fixed bugs in the MLP, norm and epilogue ops and the compile pass."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def no_backend(monkeypatch):
    """Run the frontends' own implementations (the bugs below are in those)."""
    monkeypatch.setenv("PNO_IMPL", "-backend")


jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

import physicsnemo_ops.jax as pj  # noqa: E402
import physicsnemo_ops.torch as pt  # noqa: E402

pytestmark = [pytest.mark.jax, pytest.mark.torch]

from physicsnemo_ops.torch import compiler  # noqa: E402

F = torch.nn.functional


def compiled(fn, *args):
    torch._dynamo.reset()
    backend = compiler.make_backend(inner=lambda gm, example_inputs: gm.forward)
    return torch.compile(fn, backend=backend)(*args)


def test_compile_mlp_plus_a_later_branch(no_backend):
    w1, w2, wp, x = torch.randn(16, 8), torch.randn(8, 16), torch.randn(8, 8), torch.randn(5, 8)

    def fn(x):
        y = F.linear(F.silu(F.linear(x, w1)), w2)
        return y + F.linear(x, wp)

    torch.testing.assert_close(compiled(fn, x), fn(x), rtol=1e-4, atol=1e-5)


def test_compile_mlp_plus_itself(no_backend):
    w1, w2, x = torch.randn(16, 8), torch.randn(8, 16), torch.randn(5, 8)

    def fn(x):
        y = F.linear(F.silu(F.linear(x, w1)), w2)
        return y + y

    torch.testing.assert_close(compiled(fn, x), fn(x), rtol=1e-4, atol=1e-5)


def test_compile_residual_norm_with_an_earlier_user_of_the_sum(no_backend):
    a, b, weight = torch.randn(4, 8), torch.randn(4, 8), torch.ones(8)

    def fn(a, b):
        h = a + b
        t = h * 2
        return F.layer_norm(h, (8,), weight) + t

    torch.testing.assert_close(compiled(fn, a, b), fn(a, b), rtol=1e-4, atol=1e-5)


def test_jax_layer_norm_rejects_mixed_dtypes(no_backend):
    with pytest.raises(TypeError, match="dtype"):
        pt.layer_norm(torch.zeros(3, 8, dtype=torch.bfloat16), torch.ones(8))
    with pytest.raises(TypeError, match="dtype"):
        pj.layer_norm(jnp.zeros((3, 8), jnp.bfloat16), jnp.ones(8, jnp.float32))


@pytest.mark.parametrize("frontend", ["torch", "jax"])
def test_fused_mlp_rejects_zero_input_features(no_backend, frontend):
    with pytest.raises(ValueError, match="fused_mlp"):
        if frontend == "torch":
            pt.fused_mlp(torch.zeros(5, 0), [torch.zeros(4, 0)])
        else:
            pj.fused_mlp(jnp.zeros((5, 0)), [jnp.zeros((4, 0))])


def test_cuda_out_dtype_of_python_float_is_float64():
    from physicsnemo_ops.cuda._via_torch import torch_dtype

    assert torch_dtype(float) is torch.float64
    assert torch_dtype("bfloat16") is torch.bfloat16


def test_epilogue_scale_is_one_number(no_backend):
    y = torch.ones(3, 4)
    for bad in (torch.full((4,), 2.0), torch.tensor(2.0), True):
        with pytest.raises(TypeError, match="scale"):
            pt.epilogue(y, scale=bad)
    with pytest.raises(TypeError, match="scale"):
        pj.epilogue(jnp.ones((3, 4)), scale=jnp.full((4,), 2.0))
    assert pt.epilogue(y, scale=2).sum().item() == 24.0
    assert float(pj.epilogue(jnp.ones((3, 4)), scale=2.0).sum()) == 24.0


def test_mixed_dtypes_are_rejected_outside_autocast(no_backend):
    x, w = torch.zeros(3, 8, dtype=torch.bfloat16), torch.ones(4, 8)
    with pytest.raises(TypeError, match="dtype"):
        pt.fused_mlp(x, [w])
    with pytest.raises(TypeError, match="dtype"):
        pj.fused_mlp(jnp.zeros((3, 8), jnp.bfloat16), [jnp.ones((4, 8), jnp.float32)])
    with torch.autocast("cpu", dtype=torch.bfloat16):  # as F.linear and torch's norms
        assert pt.fused_mlp(x, [w]).dtype == torch.bfloat16
        assert pt.layer_norm(x, torch.ones(8)).dtype == torch.bfloat16
        assert pt.rms_norm(x, torch.ones(8)).dtype == torch.bfloat16


@pytest.mark.parametrize("frontend", ["torch", "jax"])
def test_fused_mlp_runs_a_deep_stack(frontend):
    rng = np.random.default_rng(0)
    widths = (8, 16, 16, 16, 16, 4)
    ws = [
        rng.standard_normal((o, i)).astype(np.float32) * 0.3 for i, o in itertools.pairwise(widths)
    ]
    x = rng.standard_normal((10, 8)).astype(np.float32)
    want = x
    for k, w in enumerate(ws):
        want = want @ w.T
        if k < len(ws) - 1:
            want = want * (1 / (1 + np.exp(-want)))  # silu
    if frontend == "torch":
        got = pt.fused_mlp(torch.from_numpy(x), [torch.from_numpy(w) for w in ws]).numpy()
    else:
        got = np.asarray(pj.fused_mlp(jnp.asarray(x), [jnp.asarray(w) for w in ws]))
    np.testing.assert_allclose(got, want, rtol=2e-3, atol=2e-3)


def test_epilogue_errors_name_epilogue(no_backend):
    with pytest.raises(ValueError, match=r"^epilogue: unknown activation"):
        pt.epilogue(torch.ones(2, 2), activation="foo")


def test_compile_residual_norm_with_a_weight_computed_after_the_sum(no_backend):
    a, b, scale = torch.randn(4, 8), torch.randn(4, 8), torch.rand(8) + 0.5

    def late_weight(a, b):  # no earlier user: the fused node goes at the norm
        h = a + b
        return F.layer_norm(h, (8,), scale * 2) + h

    def late_weight_and_earlier_user(a, b):  # no valid place: left alone
        h = a + b
        t = h * 2
        return F.layer_norm(h, (8,), scale * 2) + t

    for fn in (late_weight, late_weight_and_earlier_user):
        torch.testing.assert_close(compiled(fn, a, b), fn(a, b), rtol=1e-4, atol=1e-5)


def test_compile_mlp_with_scale_then_a_later_branch(no_backend):
    w1, w2, wp, x = torch.randn(16, 8), torch.randn(8, 16), torch.randn(8, 8), torch.randn(5, 8)

    def fn(x):
        y = F.linear(F.silu(F.linear(x, w1)), w2) * 0.5
        return (y + F.linear(x, wp)).to(torch.float64)

    out = compiled(fn, x)
    assert out.dtype == torch.float64
    torch.testing.assert_close(out, fn(x), rtol=1e-4, atol=1e-5)
