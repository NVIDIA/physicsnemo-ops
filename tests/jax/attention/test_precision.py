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

"""Attention precision on the JAX frontend: per-precision accuracy classes
against fp64 (forward and gradients), the tf32 default (independent of JAX's
matmul precision config), and the allow_tf32 alias."""

import numpy as np
import pytest

from support.common import assert_precision_class

torch = pytest.importorskip("torch")

SCALE = 0.125
FP32_PRECISIONS = ["ieee", "tf32x3", "tf32"]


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


def _reference(op, args):
    a = [t.double() for t in args]
    if op in ("sdpa", "lse_reduce"):
        w = torch.softmax(torch.einsum("bhsd,bhnd->bhsn", a[0], a[1]) * SCALE, -1)
        return torch.einsum("bhsn,bhnd->bhsd", w, a[2])
    if op == "apply":
        w = torch.softmax(torch.einsum("bnhd,bhsd->bnhs", a[0], a[1]) * SCALE, -1)
        return torch.einsum("bnhs,bhsd->bnhd", w, a[2])
    w = torch.softmax(a[0], -1)
    if op == "slice_reduce":
        return torch.einsum("bnhs,bnhd->bhsd", w, a[1])
    return torch.einsum("bnhs,bhsd->bnhd", w, a[1])


def _reference_grads(op, args, cot):
    leaves = [t.detach().double().requires_grad_(True) for t in args]
    (_reference(op, leaves) * cot).sum().backward()
    return [t.grad for t in leaves]


def _jax_case(op, seed=0):
    jnp = pytest.importorskip("jax.numpy")
    host = [t.cpu().numpy() for t in _inputs(op, seed)]
    return host, [jnp.asarray(h) for h in host]


def _jax_call(op, args, **kw):
    import physicsnemo_ops.jax as pj

    fn = {"sdpa": pj.attn_sdpa, "lse_reduce": pj.attn_lse_reduce, "apply": pj.attn_apply}[op]
    return fn(*args, scale=SCALE, **kw)


@pytest.mark.gpu
@pytest.mark.jax
@pytest.mark.parametrize("precision", FP32_PRECISIONS)
@pytest.mark.parametrize("op", ["sdpa", "lse_reduce", "apply"])
def test_jax_fp32_precision_class(op, precision):
    import jax

    host, args = _jax_case(op)
    ref = _reference(op, [torch.from_numpy(h) for h in host])
    out = _jax_call(op, args, precision=precision)
    assert_precision_class(np.asarray(out), ref, precision, msg=f"{op}/{precision}")

    # Gradients fall in the same precision class.
    cot = np.random.default_rng(3).standard_normal(out.shape).astype(np.float32)

    def loss(*a):
        return (_jax_call(op, a, precision=precision) * cot).sum()

    grads = jax.grad(loss, argnums=(0, 1, 2))(*args)
    ref_grads = _reference_grads(
        op, [torch.from_numpy(h) for h in host], torch.from_numpy(cot).double()
    )
    for i, (g, r) in enumerate(zip(grads, ref_grads, strict=True)):
        assert_precision_class(np.asarray(g), r, precision, msg=f"{op} grad[{i}]")


@pytest.mark.gpu
@pytest.mark.jax
@pytest.mark.parametrize("op", ["sdpa", "lse_reduce", "apply"])
def test_jax_default_is_tf32_regardless_of_matmul_precision_config(op):
    import jax
    from physicsnemo_ops import _backend

    if not _backend.enabled():
        pytest.skip("the tf32 default needs the backend; jnp math follows JAX's matmul precision")

    _, args = _jax_case(op)
    tf32 = np.asarray(_jax_call(op, args, precision="tf32"))
    assert not np.array_equal(tf32, np.asarray(_jax_call(op, args, precision="ieee")))
    assert jax.config.jax_default_matmul_precision is None
    np.testing.assert_array_equal(np.asarray(_jax_call(op, args)), tf32)
    for value in ("highest", "float32", "tensorfloat32"):
        with jax.default_matmul_precision(value):
            np.testing.assert_array_equal(
                np.asarray(jax.jit(lambda *a: _jax_call(op, a))(*args)), tf32
            )


@pytest.mark.gpu
@pytest.mark.jax
def test_jax_allow_tf32_alias_and_conflict():
    _, args = _jax_case("sdpa")
    np.testing.assert_array_equal(
        np.asarray(_jax_call("sdpa", args, allow_tf32=False)),
        np.asarray(_jax_call("sdpa", args, precision="ieee")),
    )
    with pytest.raises(ValueError, match="conflicts with allow_tf32"):
        _jax_call("sdpa", args, precision="ieee", allow_tf32=True)
