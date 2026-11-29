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
If the op launched on the wrong stream (e.g. the default stream), it would
race the producer and read garbage."""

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


@pytest.mark.cupy
def test_cupy_non_default_stream():
    import cupy

    from physicsnemo_ops.cuda import scatter

    base, ids, expected = _make_inputs()
    stream = cupy.cuda.Stream(non_blocking=True)
    with stream:
        d_base = cupy.asarray(base)
        d_ids = cupy.asarray(ids)
        # Dependent producer work, enqueued on the same non-default stream:
        data = d_base * 2 + 1
        out = scatter(data, d_ids, SEGMENTS)
    stream.synchronize()
    np.testing.assert_allclose(cupy.asnumpy(out), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.cupy
def test_radius_search_cupy_non_default_stream():
    import cupy

    from physicsnemo_ops.cuda import radius_search

    rng = np.random.default_rng(123)
    base = rng.standard_normal((200_000, 3)).astype(np.float32)
    stream = cupy.cuda.Stream(non_blocking=True)
    with stream:
        device_base = cupy.asarray(base)
        points = device_base * 2.0 + 1.0
        indices, counts = radius_search(points, points[:128], 1e-6, 1)
    stream.synchronize()
    np.testing.assert_array_equal(cupy.asnumpy(counts), np.ones(128, dtype=np.int32))
    np.testing.assert_array_equal(cupy.asnumpy(indices[:, 0]), np.arange(128, dtype=np.int32))


@pytest.mark.cupy
def test_fused_mlp_cupy_non_default_stream():
    import cupy

    from physicsnemo_ops.cuda import fused_mlp

    rng = np.random.default_rng(7)
    w = [
        (rng.standard_normal((64, 32)) * 0.2).astype(np.float32),
        (rng.standard_normal((16, 64)) * 0.2).astype(np.float32),
    ]
    base = rng.standard_normal((50_000, 32)).astype(np.float32)
    stream = cupy.cuda.Stream(non_blocking=True)
    with stream:
        d_w = [cupy.asarray(t) for t in w]
        x = cupy.asarray(base) * 2 + 1  # produced on this stream
        out = fused_mlp(x, d_w, None, activation="relu")
    stream.synchronize()
    h = np.maximum((base * 2 + 1) @ w[0].T, 0)
    ref = h @ w[1].T
    got = cupy.asnumpy(out)
    assert np.abs(got - ref).max() / np.abs(ref).max() < 2e-3  # tf32 class


@pytest.mark.cupy
def test_sdf_cupy_non_default_stream():
    import cupy

    from physicsnemo_ops.cuda import sdf_build, sdf_query
    from support import sdf_meshes as meshes

    v, f = meshes.uv_sphere(20, 40)
    stream = cupy.cuda.Stream(non_blocking=True)
    with stream:
        verts = cupy.asarray(v) * 2.0
        faces = cupy.asarray(f)
        q = cupy.random.random((20_000, 3), dtype=cupy.float32) * 6 - 3
        structure = sdf_build(verts, faces)
        sdf, _, _ = sdf_query(structure, q)
    stream.synchronize()
    r = cupy.linalg.norm(q, axis=-1)
    assert float(cupy.abs(sdf - (r - 2.0)).max()) < 3e-2
