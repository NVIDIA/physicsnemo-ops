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

"""Torch transform coverage: opcheck (mechanical registration validation),
gradcheck/gradgradcheck, torch.compile, vmap."""

from __future__ import annotations

import re

import numpy as np
import pytest

from support.oracles import segment_sum as segment_sum_reference

pytestmark = [pytest.mark.gpu, pytest.mark.torch]

torch = pytest.importorskip("torch")

N, C, SEGMENTS = 64, 4, 9


@pytest.fixture
def inputs():
    g = torch.Generator(device="cuda").manual_seed(7)
    data = torch.randn(N, C, generator=g, device="cuda")
    ids = torch.randint(0, SEGMENTS, (N,), generator=g, device="cuda")
    return data, ids


def test_forward_matches_reference(inputs):
    from physicsnemo_ops.torch import scatter

    data, ids = inputs
    expected = segment_sum_reference(data.cpu().numpy(), ids.cpu().numpy(), SEGMENTS)
    out = scatter(data, ids, SEGMENTS)
    np.testing.assert_allclose(out.cpu().numpy(), expected, rtol=1e-5, atol=1e-6)


def test_opcheck(inputs):
    """Mechanically validates schema, fake tensor, autograd, and vmap rules."""
    from physicsnemo_ops.torch.scatter import _scatter_sum_op

    data, ids = inputs
    torch.library.opcheck(_scatter_sum_op, (data.requires_grad_(), ids, SEGMENTS))


def test_gradcheck_and_gradgradcheck(inputs):
    from physicsnemo_ops.torch import scatter

    data, ids = inputs
    data = data[:16].double().requires_grad_()

    def f(x):
        return scatter(x, ids[:16], SEGMENTS)

    assert torch.autograd.gradcheck(f, (data,))
    assert torch.autograd.gradgradcheck(f, (data,))


def test_backward_is_gather(inputs):
    from physicsnemo_ops.torch import scatter

    data, ids = inputs
    data = data.requires_grad_()
    out = scatter(data, ids, SEGMENTS)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)
    torch.testing.assert_close(data.grad, grad_out[ids])


def test_torch_compile_fullgraph(inputs):
    from physicsnemo_ops.torch import scatter

    data, ids = inputs

    def f(x, i):
        return scatter(x * 2 + 1, i, SEGMENTS).sum(dim=0)

    eager = f(data, ids)
    compiled = torch.compile(f, fullgraph=True)(data, ids)
    torch.testing.assert_close(eager, compiled)


def test_vmap_matches_loop(inputs):
    from physicsnemo_ops.torch import scatter

    data, ids = inputs
    batch = torch.stack([data, data * 2, data - 1])  # [B, N, C]

    batched = torch.vmap(lambda x: scatter(x, ids, SEGMENTS))(batch)
    looped = torch.stack([scatter(b, ids, SEGMENTS) for b in batch])
    torch.testing.assert_close(batched, looped)


def test_grad_under_compile(inputs):
    from physicsnemo_ops.torch import scatter

    data, ids = inputs
    data = data.requires_grad_()

    @torch.compile(fullgraph=True)
    def f(x):
        return scatter(x, ids, SEGMENTS).square().sum()

    f(data).backward()
    assert data.grad is not None and data.grad.shape == data.shape


def test_fast_path_matches_op_and_stays_out_of_autograd(inputs):
    """Plain eager inference calls skip the custom-op dispatcher; results must
    be identical and carry no grad_fn."""
    from physicsnemo_ops.torch import scatter
    from physicsnemo_ops.torch.scatter import _scatter_sum_op

    data, ids = inputs
    fast = scatter(data, ids, SEGMENTS)  # no dispatch feature active
    via_op = _scatter_sum_op(data, ids, SEGMENTS)
    torch.testing.assert_close(fast, via_op)
    assert fast.grad_fn is None

    # requires_grad routes through the op and builds the graph
    g = scatter(data.clone().requires_grad_(), ids, SEGMENTS)
    assert g.grad_fn is not None


def test_cpu_and_gpu_agree(inputs):
    """CPU and CUDA paths produce the same result on the same data."""
    from physicsnemo_ops.torch import scatter

    data, ids = inputs
    gpu = scatter(data, ids, SEGMENTS)
    cpu = scatter(data.cpu(), ids.cpu(), SEGMENTS)
    torch.testing.assert_close(cpu, gpu.cpu(), rtol=1e-5, atol=1e-5)


def test_deterministic_mode_sums_in_a_fixed_order(deterministic):
    """Under the switch a floating sum is the fixed-order sum over the index plan."""
    from physicsnemo_ops.torch import index_plan, scatter

    values = torch.randn(1000, 3)
    index = torch.randint(0, 4, (1000,))
    out = scatter(values, index, 4)
    assert torch.equal(out, scatter(values, index, 4, plan=index_plan(index, 4)))
    assert torch.equal(out, scatter(values, index, 4))
    torch.testing.assert_close(out, torch.zeros(4, 3).index_add(0, index, values))


def test_validation_is_the_op_definitions():
    """The frontend raises the op definition's errors: one contract for every frontend."""
    from physicsnemo_ops.ops.scatter import SCATTER
    from physicsnemo_ops.torch import scatter
    from physicsnemo_ops.torch._spec import spec

    data, ids = torch.randn(10, 3), torch.zeros(10, dtype=torch.int64)
    bad_calls = [
        (torch.tensor(1.0), ids, 4, None),  # data has no row axis
        (data, ids[:5], 4, None),  # one id per row
        (data, ids[:, None], 4, None),  # ids are 1-D
        (data, ids.float(), 4, None),  # ids are integers
        (data.to(torch.uint8), ids, 4, None),  # data dtype
        (data, ids, -1, None),
        (data, ids, 0, None),  # no segments for 10 rows
        (data, ids, 4, torch.zeros(5, 3)),  # init has the output's shape
        (data, ids, 4, torch.zeros(4, 3, dtype=torch.float64)),  # ... and dtype
    ]
    for d, i, num_segments, init in bad_calls:
        with pytest.raises((TypeError, ValueError)) as want:
            SCATTER.validate(spec(d), spec(i), num_segments, None if init is None else spec(init))
        with pytest.raises(type(want.value), match=re.escape(str(want.value))):
            scatter(d, i, num_segments, init)
