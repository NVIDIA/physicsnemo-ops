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

"""Stream-ordering correctness: run the op on a NON-default stream with a
dependent producer immediately upstream, never synchronizing until the end.
If the op ran on the wrong stream (e.g. the default stream), it would race
the producer and read garbage. One test per op family."""

from __future__ import annotations

import numpy as np
import pytest

from support.oracles import segment_sum as segment_sum_reference

pytestmark = pytest.mark.gpu

N, C, SEGMENTS = 1_000_000, 8, 64


def _make_inputs():
    rng = np.random.default_rng(42)
    base = rng.standard_normal((N, C)).astype(np.float32)
    ids = rng.integers(0, SEGMENTS, size=N, dtype=np.int64)
    # The producer computes data = base * 2 + 1 on-stream before the op runs.
    return base, ids, segment_sum_reference(base * 2 + 1, ids, SEGMENTS)


@pytest.mark.torch
def test_torch_non_default_stream():
    import torch
    from physicsnemo_ops.torch import scatter

    base, ids, expected = _make_inputs()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        d_base = torch.from_numpy(base).cuda(non_blocking=True)
        d_ids = torch.from_numpy(ids).cuda(non_blocking=True)
        data = d_base * 2 + 1
        out = scatter(data, d_ids, SEGMENTS)
    stream.synchronize()
    np.testing.assert_allclose(out.cpu().numpy(), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.torch
def test_radius_search_torch_non_default_stream():
    import torch
    from physicsnemo_ops.torch import radius_search

    rng = np.random.default_rng(123)
    base = rng.standard_normal((200_000, 3)).astype(np.float32)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        device_base = torch.from_numpy(base).cuda(non_blocking=True)
        points = device_base * 2.0 + 1.0
        indices, counts = radius_search(points, points[:128], 1e-6, 1)
    stream.synchronize()
    np.testing.assert_array_equal(counts.cpu().numpy(), np.ones(128, dtype=np.int32))
    np.testing.assert_array_equal(indices[:, 0].cpu().numpy(), np.arange(128, dtype=np.int32))


@pytest.mark.gpu
@pytest.mark.torch
def test_fused_mlp_torch_non_default_stream():
    import torch
    from physicsnemo_ops.torch import fused_mlp

    gen = torch.Generator().manual_seed(0)
    w = [
        (torch.randn(64, 32, generator=gen) * 0.2).cuda(),
        (torch.randn(16, 64, generator=gen) * 0.2).cuda(),
    ]
    b = [torch.zeros(64, device="cuda"), torch.zeros(16, device="cuda")]
    base = torch.randn(50_000, 32, generator=gen).cuda()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = base * 2 + 1  # produced on this stream; the op must see it in order
        out = fused_mlp(x, w, b, activation="silu")
    stream.synchronize()
    ref = torch.nn.functional.linear(
        torch.nn.functional.silu(torch.nn.functional.linear(base * 2 + 1, w[0], b[0])), w[1], b[1]
    )
    assert ((out - ref).abs().max() / ref.abs().max()).item() < 2e-3


@pytest.mark.torch
def test_sdf_torch_non_default_stream():
    import torch
    from physicsnemo_ops.torch import sdf_build, sdf_query
    from support import sdf_meshes as meshes

    v, f = meshes.uv_sphere(20, 40)
    base = torch.from_numpy(v)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        verts = base.cuda(non_blocking=True) * 2.0  # radius-2 sphere produced on-stream
        faces = torch.from_numpy(f).cuda(non_blocking=True)
        q = torch.rand(20_000, 3, device="cuda") * 6 - 3
        structure = sdf_build(verts, faces)
        sdf, _, _ = sdf_query(structure, q)
    stream.synchronize()
    r = q.norm(dim=-1)
    assert (sdf - (r - 2.0)).abs().max().item() < 3e-2  # 20x40 facets, radius 2
