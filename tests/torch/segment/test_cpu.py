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

"""CPU op coverage — deliberately NOT gpu-marked: this file is the numerical
suite for GPU-less machines.

CPU semantics vs CUDA: same op contracts; float sums are not bitwise
deterministic across runs, integer sums are exact."""

from __future__ import annotations

import numpy as np
import pytest

from support.oracles import segment_sum as segment_sum_reference

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.torch

N, C, SEGMENTS = 5_000, 3, 64


@pytest.fixture
def inputs():
    rng = np.random.default_rng(13)
    data = torch.from_numpy(rng.standard_normal((N, C)).astype(np.float32))
    ids = torch.from_numpy(rng.integers(0, SEGMENTS, N))
    return data, ids


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int32, torch.int64])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_segment_sum_cpu_matches_reference(dtype, index_dtype):
    from physicsnemo_ops.torch import scatter

    rng = np.random.default_rng(3)
    if dtype.is_floating_point:
        data = torch.from_numpy(rng.standard_normal((N, C))).to(dtype)
    else:
        data = torch.from_numpy(rng.integers(-50, 50, (N, C))).to(dtype)
    ids = torch.from_numpy(rng.integers(0, SEGMENTS, N)).to(index_dtype)

    expected = segment_sum_reference(data.numpy(), ids.numpy(), SEGMENTS)
    out = scatter(data, ids, SEGMENTS)
    assert out.device.type == "cpu"
    np.testing.assert_allclose(out.numpy(), expected, rtol=1e-5, atol=1e-5)


def test_segment_sum_cpu_init_and_grads(inputs):
    from physicsnemo_ops.torch import scatter

    data, ids = inputs
    base = torch.randn(SEGMENTS, C)
    out = scatter(data, ids, SEGMENTS, base)
    torch.testing.assert_close(out, base + scatter(data, ids, SEGMENTS))

    x = data[:256].double().requires_grad_()
    b = base.double().requires_grad_()
    assert torch.autograd.gradcheck(lambda x, b: scatter(x, ids[:256], SEGMENTS, b), (x, b))


def test_segment_sum_cpu_vmap_and_compile(inputs):
    from physicsnemo_ops.torch import scatter

    data, ids = inputs
    batch = torch.stack([data, data * 2])
    batched = torch.vmap(lambda x: scatter(x, ids, SEGMENTS))(batch)
    looped = torch.stack([scatter(b, ids, SEGMENTS) for b in batch])
    torch.testing.assert_close(batched, looped)

    compiled = torch.compile(lambda x: scatter(x, ids, SEGMENTS), fullgraph=True)
    torch.testing.assert_close(compiled(data), scatter(data, ids, SEGMENTS))


def test_segment_sum_cpu_half(inputs):
    # 16-bit floats are served on CPU and match a float64 sum.
    from physicsnemo_ops.torch import scatter

    data, ids = inputs
    out = scatter(data.half(), ids, SEGMENTS)
    want = scatter(data.half().double(), ids, SEGMENTS)
    assert out.dtype == torch.float16
    torch.testing.assert_close(out.double(), want, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("kind", ["min", "max"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int64])
def test_segment_reduce_cpu_matches_reference(kind, dtype):
    from physicsnemo_ops import torch as pno_torch

    rng = np.random.default_rng(7)
    if dtype.is_floating_point:
        data = torch.from_numpy(rng.standard_normal((N, C)) * 100).to(dtype)
    else:
        data = torch.from_numpy(rng.integers(-1000, 1000, (N, C))).to(dtype)
    # leave the last few segments empty: they must come out 0
    ids = torch.from_numpy(rng.integers(0, SEGMENTS - 4, N))

    np_data, np_ids = data.numpy(), ids.numpy()
    from support.oracles import segment_reduce

    expected = segment_reduce(kind, np_data, np_ids, SEGMENTS)  # empty segments are 0
    out = pno_torch.scatter(data, ids, SEGMENTS, reduce=kind)
    assert out.device.type == "cpu"
    np.testing.assert_array_equal(out.numpy(), expected)


def test_segment_reduce_cpu_init_include_self(inputs):
    from physicsnemo_ops.torch import scatter

    data, ids = inputs
    base = torch.randn(SEGMENTS, C) * 100
    out = scatter(data, ids, SEGMENTS, base, reduce="min")
    torch.testing.assert_close(out, torch.minimum(base, scatter(data, ids, SEGMENTS, reduce="min")))
