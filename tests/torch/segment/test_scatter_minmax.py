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

"""segment_min / segment_max: init= include-self semantics vs numpy,
forward-only enforcement, and opcheck."""

from __future__ import annotations

import re

import numpy as np
import pytest

from support.oracles import segment_reduce as reference

pytestmark = pytest.mark.gpu

N, C, SEGMENTS = 200, 3, 16  # SEGMENTS chosen so some segments are empty


def make_case(dtype, seed=5):
    rng = np.random.default_rng(seed)
    if np.issubdtype(np.dtype(dtype), np.integer):
        data = rng.integers(-1000, 1000, size=(N, C)).astype(dtype)
    else:
        data = (rng.standard_normal((N, C)) * 100).astype(dtype)
    # ids drawn from [0, SEGMENTS-4): the last few segments stay empty
    ids = rng.integers(0, SEGMENTS - 4, N).astype(np.int64)
    return data, ids


@pytest.mark.torch
def test_init_include_self_semantics():
    """init= reduces against existing content."""
    import torch
    from physicsnemo_ops.torch import scatter

    data, ids = make_case(np.int64)
    base = np.random.default_rng(9).integers(-1000, 1000, size=(SEGMENTS, C)).astype(np.int64)
    out = scatter(
        torch.from_numpy(data).cuda(),
        torch.from_numpy(ids).cuda(),
        SEGMENTS,
        torch.from_numpy(base).cuda(),
        reduce="min",
    )
    np.testing.assert_array_equal(
        out.cpu().numpy(), reference("min", data, ids, SEGMENTS, init=base)
    )


@pytest.mark.torch
def test_gradient_goes_to_the_lowest_index_extremum():
    import torch
    from physicsnemo_ops.torch import scatter

    x = torch.tensor([[1.0], [1.0], [3.0], [2.0]], device="cuda", requires_grad=True)
    ids = torch.tensor([0, 0, 0, 2], device="cuda")
    out = scatter(x, ids, 3, reduce="min")
    assert out.ravel().tolist() == [1.0, 0.0, 2.0]  # the empty row is 0
    out.sum().backward()
    assert x.grad.ravel().tolist() == [1.0, 0.0, 0.0, 1.0]


@pytest.mark.torch
def test_opcheck():
    import torch
    from physicsnemo_ops.ops.scatter import MAX_OP_CODE, MIN_OP_CODE
    from physicsnemo_ops.torch.scatter import _scatter_extremum_op

    data, ids = make_case(np.float32)
    args = (torch.from_numpy(data).cuda(), torch.from_numpy(ids).cuda(), SEGMENTS)
    # No autograd registration -> skip the autograd consistency checks.
    tests = ["test_schema", "test_faketensor"]
    torch.library.opcheck(_scatter_extremum_op, (*args, MIN_OP_CODE), test_utils=tests)
    torch.library.opcheck(_scatter_extremum_op, (*args, MAX_OP_CODE), test_utils=tests)


@pytest.mark.torch
@pytest.mark.parametrize("reduce", ["min", "max"])
def test_validation_is_the_op_definitions(reduce):
    """The frontend raises the op definition's errors: one contract for every frontend."""
    import torch
    from physicsnemo_ops import torch as pno_torch
    from physicsnemo_ops._core.registry import OPS
    from physicsnemo_ops.torch._spec import spec

    op, opdef = pno_torch.scatter, OPS["scatter"]
    data, ids = torch.randn(10, 3), torch.zeros(10, dtype=torch.int64)
    bad_calls = [
        (data, ids[:5], 4, None),  # one id per row
        (data, ids.float(), 4, None),  # ids are integers
        (data.half(), ids, 4, None),  # no half precision
        (data, ids, 0, None),  # no segments for 10 rows
        (data, ids, 4, torch.zeros(5, 3)),  # init has the output's shape
        (data, ids, 4, torch.zeros(4, 3, dtype=torch.float64)),  # ... and dtype
    ]
    for d, i, num_segments, init in bad_calls:
        with pytest.raises((TypeError, ValueError)) as want:
            opdef.validate(
                spec(d), spec(i), num_segments, None if init is None else spec(init), reduce=reduce
            )
        with pytest.raises(type(want.value), match=re.escape(str(want.value))):
            op(d, i, num_segments, init, reduce=reduce)
