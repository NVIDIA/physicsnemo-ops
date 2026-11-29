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

"""Known bugs in the CuPy frontend (GPU only): each test fails until its bug is fixed."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
cupy = pytest.importorskip("cupy")

import physicsnemo_ops.cuda as pc  # noqa: E402
import physicsnemo_ops.torch as pt  # noqa: E402
from physicsnemo_ops import _backend  # noqa: E402

pytestmark = [pytest.mark.gpu, pytest.mark.cupy, pytest.mark.torch]


def bug(reason):
    """Mark a test of a known bug: it must fail until the bug is fixed, then the mark goes."""
    return pytest.mark.xfail(strict=True, reason=reason)


def rand(*shape, seed=0, dtype=torch.float32):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, generator=gen, device="cuda").to(dtype)


def c(t):
    return cupy.from_dlpack(t.contiguous())


def close(got, want, tol=1e-5):
    torch.testing.assert_close(torch.from_dlpack(got), want, rtol=tol, atol=tol)


def test_rms_norm_with_a_residual():
    x, residual = rand(4, 300, 32), rand(4, 300, 32, seed=1)
    close(pc.rms_norm(c(x), residual=c(residual)), pt.rms_norm(x, residual=residual))


def test_fused_mlp_in_float64_falls_back():
    if not _backend.enabled():
        pytest.xfail("without the backend the call already runs through torch")
    x, w = rand(100, 16, dtype=torch.float64), rand(8, 16, seed=1, dtype=torch.float64)
    close(pc.fused_mlp(c(x), [c(w)]), pt.fused_mlp(x, [w]), tol=1e-12)


def test_fused_mlp_exact_route(monkeypatch):
    if not _backend.enabled():
        pytest.xfail("without the backend the call already runs through torch")
    monkeypatch.setenv("PNO_FUSED_MLP_ROUTE", "exact")
    x, w1, w2 = rand(4000, 64), rand(64, 64, seed=1) * 0.2, rand(8, 64, seed=2) * 0.2
    torch.testing.assert_close(
        torch.from_dlpack(pc.fused_mlp(c(x), [c(w1), c(w2)])),
        pt.fused_mlp(x, [w1, w2]),
        rtol=0,
        atol=0,
    )


def test_attention_in_float64_falls_back():
    q, k, v = (rand(1, 2, s, 16, seed=i, dtype=torch.float64) for i, s in enumerate((8, 40, 40)))
    close(pc.attn_sdpa(c(q), c(k), c(v)), pt.attn_sdpa(q, k, v), tol=1e-9)


def test_attention_accepts_a_numpy_float_scale():
    q, k, v = (rand(1, 2, s, 16, seed=i) for i, s in enumerate((8, 40, 40)))
    close(
        pc.attn_sdpa(c(q), c(k), c(v), scale=np.float32(0.5)),
        pt.attn_sdpa(q, k, v, scale=0.5),
        tol=1e-3,
    )


def test_sdf_query_rejects_a_plain_tuple():
    v = cupy.asarray(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32))
    f = cupy.asarray(np.array([[0, 1, 2]], np.int32))
    structure = pc.sdf_build(v, f)
    with pytest.raises(TypeError):
        pc.sdf_query(tuple(structure), cupy.zeros((4, 3), cupy.float32))
