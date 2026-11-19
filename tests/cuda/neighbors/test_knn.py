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

"""knn on CuPy arrays: exact parity vs the oracle, and batched clouds equal
per-cloud calls."""

from __future__ import annotations

import numpy as np
import pytest

from support.oracles import assert_knn_exact as check_exact


def surface(rng, n):
    """Car-like superellipsoid shell."""
    v = rng.standard_normal((n, 3)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
    half = np.array([2.0, 0.8, 0.6], dtype=np.float32)
    r = np.sum(np.abs(v / half) ** 4, axis=1, keepdims=True) ** -0.25
    return (v * r).astype(np.float32)


LAYOUTS = {
    "uniform": lambda rng, n: rng.random((n, 3), dtype=np.float32),
    "surface": surface,
    "negative": lambda rng, n: (rng.random((n, 3)) * 20 - 10).astype(np.float32),
    "clustered": lambda rng, n: np.concatenate(
        [rng.standard_normal((n // 2, 3)) * 0.01, rng.standard_normal((n - n // 2, 3)) * 10]
    ).astype(np.float32),
}


def make_case(layout, n=20_000, q=5_000, seed=3):
    rng = np.random.default_rng(seed)
    return LAYOUTS[layout](rng, n), LAYOUTS[layout](rng, q)


@pytest.mark.gpu
@pytest.mark.cupy
class TestKnnCupy:
    def test_exact(self):
        import cupy

        from physicsnemo_ops.cuda import knn

        pts_np, qry_np = make_case("uniform")
        idx, d2 = knn(cupy.asarray(pts_np), cupy.asarray(qry_np), 8)
        check_exact(pts_np, qry_np, cupy.asnumpy(idx), cupy.asnumpy(d2), 8)

    def test_batched_matches_per_cloud(self):
        import cupy

        from physicsnemo_ops.cuda import knn

        rng = np.random.default_rng(5)
        pts_np = np.stack([LAYOUTS[lay](rng, 2_000) for lay in ("surface", "clustered")])
        qry_np = np.stack([LAYOUTS[lay](rng, 300) for lay in ("surface", "clustered")])
        idx, d2 = knn(cupy.asarray(pts_np), cupy.asarray(qry_np), 4)
        assert idx.shape == (2, 300, 4)
        for b in range(2):
            ref_idx, ref_d2 = knn(cupy.asarray(pts_np[b]), cupy.asarray(qry_np[b]), 4)
            np.testing.assert_array_equal(cupy.asnumpy(idx[b]), cupy.asnumpy(ref_idx))
            np.testing.assert_array_equal(cupy.asnumpy(d2[b]), cupy.asnumpy(ref_d2))
