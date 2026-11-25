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

"""The init= accumulate-into-base variant: out = init + scattered."""

from __future__ import annotations

import numpy as np
import pytest

from support.oracles import segment_sum

pytestmark = pytest.mark.gpu

N, C, SEGMENTS = 128, 4, 16


def _numpy_case(seed=3):
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((N, C)).astype(np.float32)
    ids = rng.integers(0, SEGMENTS, N).astype(np.int64)
    base = rng.standard_normal((SEGMENTS, C)).astype(np.float32)
    expected = base.astype(np.float64) + segment_sum(data.astype(np.float64), ids, SEGMENTS)
    return data, ids, base, expected.astype(np.float32)


@pytest.mark.torch
def test_torch_init_matches_composition():
    import torch
    from physicsnemo_ops.torch import scatter

    data, ids, base, expected = _numpy_case()
    out = scatter(
        torch.from_numpy(data).cuda(),
        torch.from_numpy(ids).cuda(),
        SEGMENTS,
        torch.from_numpy(base).cuda(),
    )
    np.testing.assert_allclose(out.cpu().numpy(), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.torch
def test_torch_init_gradients():
    import torch
    from physicsnemo_ops.torch import scatter

    data, ids, base, _ = _numpy_case()
    x = torch.from_numpy(data).double().cuda().requires_grad_()
    b = torch.from_numpy(base).double().cuda().requires_grad_()
    ids_t = torch.from_numpy(ids).cuda()

    assert torch.autograd.gradcheck(lambda x, b: scatter(x, ids_t, SEGMENTS, b), (x, b))

    out = scatter(x, ids_t, SEGMENTS, b)
    go = torch.randn_like(out)
    out.backward(go)
    torch.testing.assert_close(b.grad, go)  # grad_init is identity
    torch.testing.assert_close(x.grad, go[ids_t])


@pytest.mark.torch
def test_torch_init_opcheck():
    import torch
    from physicsnemo_ops.torch.scatter import _scatter_sum_op

    data, ids, base, _ = _numpy_case()
    args = (
        torch.from_numpy(data).cuda().requires_grad_(),
        torch.from_numpy(ids).cuda(),
        SEGMENTS,
        torch.from_numpy(base).cuda().requires_grad_(),
    )
    torch.library.opcheck(_scatter_sum_op, args)
