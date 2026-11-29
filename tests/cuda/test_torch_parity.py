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

"""CuPy ops that run through the torch frontend: epilogue, the norms, the
one-shot SDF and the epilogue arguments of ``fused_mlp``, against torch."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
cupy = pytest.importorskip("cupy")

import physicsnemo_ops.cuda as pc  # noqa: E402
import physicsnemo_ops.torch as pt  # noqa: E402
from support import sdf_meshes as meshes  # noqa: E402

pytestmark = [pytest.mark.gpu, pytest.mark.cupy, pytest.mark.torch]


def rand(*shape, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, generator=gen, device="cuda")


def c(t):
    return cupy.from_dlpack(t.contiguous())


def close(got, want, tol=1e-5):
    got = torch.from_dlpack(got)
    assert got.shape == want.shape and got.dtype == want.dtype
    torch.testing.assert_close(got, want, rtol=tol, atol=tol)


def test_epilogue():
    y, bias, residual = rand(5, 700, 16), rand(16, seed=1), rand(5, 700, 16, seed=2)
    kwargs = {"activation": "silu", "scale": 0.5}
    close(
        pc.epilogue(c(y), bias=c(bias), residual=c(residual), **kwargs),
        pt.epilogue(y, bias=bias, residual=residual, **kwargs),
    )
    close(pc.epilogue(c(y), out_dtype=cupy.float16), pt.epilogue(y, out_dtype=torch.float16))
    close(pc.epilogue(c(y), out_dtype="bfloat16"), pt.epilogue(y, out_dtype=torch.bfloat16))


def test_norms():
    x, weight, bias, residual = (
        rand(4, 300, 32),
        rand(32, seed=1),
        rand(32, seed=2),
        rand(4, 300, 32, seed=3),
    )
    close(pc.layer_norm(c(x), c(weight), c(bias)), pt.layer_norm(x, weight, bias))
    close(pc.rms_norm(c(x), c(weight)), pt.rms_norm(x, weight))
    got = pc.layer_norm(c(x), residual=c(residual), return_residual=True)
    want = pt.layer_norm(x, residual=residual, return_residual=True)
    for g, w in zip(got, want, strict=True):
        close(g, w)


def test_signed_distance_field():
    v, f = meshes.uv_sphere(20, 40)
    v, f = torch.from_numpy(v).cuda(), torch.from_numpy(f).cuda()
    q = rand(2000, 3) * 1.5
    got = pc.signed_distance_field(c(v), c(f), c(q), sign="winding_number")
    want = pt.signed_distance_field(v, f, q, sign="winding_number")
    assert len(got) == 3
    for g, w in zip(got, want, strict=True):
        close(g, w)


def test_fused_mlp_epilogue_arguments():
    x, residual = rand(4000, 16), rand(4000, 8, seed=1)
    weights, biases = (
        [rand(32, 16, seed=2) * 0.2, rand(8, 32, seed=3) * 0.2],
        [rand(32, seed=4), None],
    )
    kwargs = {"activation": "relu", "scale": 0.5}
    got = pc.fused_mlp(
        c(x), [c(w) for w in weights], [c(biases[0]), None], residual=c(residual), **kwargs
    )
    close(got, pt.fused_mlp(x, weights, biases, residual=residual, **kwargs), tol=1e-3)
    exact = pc.fused_mlp(c(x), [c(w) for w in weights], [c(biases[0]), None], allow_tf32=False)
    close(exact, pt.fused_mlp(x, weights, biases, allow_tf32=False))
