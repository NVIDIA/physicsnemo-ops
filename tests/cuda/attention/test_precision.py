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

"""Attention precision on the generic CUDA frontend: the tf32 default is
independent of CUPY_TF32, and allow_tf32 is an alias of precision."""

import pytest

torch = pytest.importorskip("torch")

SCALE = 0.125


def _randn(gen, *shape):
    return torch.randn(*shape, generator=gen).float().cuda()


def _inputs(op, seed=0):
    gen = torch.Generator().manual_seed(seed)
    if op in ("sdpa", "lse_reduce"):
        n_q = 48 if op == "sdpa" else 32
        return (_randn(gen, 1, 2, n_q, 64), _randn(gen, 1, 2, 400, 64), _randn(gen, 1, 2, 400, 64))
    if op == "apply":
        return (_randn(gen, 1, 400, 2, 64), _randn(gen, 1, 2, 32, 64), _randn(gen, 1, 2, 32, 64))
    raise ValueError(op)


@pytest.mark.gpu
@pytest.mark.parametrize("op", ["sdpa", "apply"])
def test_cuda_frontend_default_is_tf32_regardless_of_cupy_tf32(op, monkeypatch):
    import physicsnemo_ops.cuda as pc
    from physicsnemo_ops import _backend

    if not _backend.enabled():
        pytest.skip("the tf32 default needs the backend; torch math follows torch's flags")

    args = _inputs(op)
    if op == "sdpa":
        call = lambda **kw: pc.attn_sdpa(*args, scale=SCALE, **kw)
    else:
        call = lambda **kw: pc.attn_apply(*args, scale=SCALE, **kw)
    tf32 = call(precision="tf32")
    assert not torch.equal(tf32, call(precision="ieee"))
    for value in (None, "0", "1"):
        if value is None:
            monkeypatch.delenv("CUPY_TF32", raising=False)
        else:
            monkeypatch.setenv("CUPY_TF32", value)
        assert torch.equal(call(), tf32), value
    assert torch.equal(call(allow_tf32=False), call(precision="ieee"))
    with pytest.raises(ValueError, match="conflicts"):
        call(precision="ieee", allow_tf32=True)
