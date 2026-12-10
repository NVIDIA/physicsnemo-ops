# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""farthest_point_sampling on CuPy arrays: exact parity vs the oracle for the
small and large routes, batched clouds, and argument errors."""

from __future__ import annotations

import numpy as np
import pytest

from support import oracles


@pytest.mark.gpu
@pytest.mark.cupy
class TestFarthestPointSamplingCupy:
    @pytest.mark.parametrize("n", [2_000, 10_000])
    def test_matches_oracle(self, n):
        import cupy

        from physicsnemo_ops.cuda import farthest_point_sampling

        pts = np.random.default_rng(n).random((2, n, 3), dtype=np.float32)
        start = np.array([7, n - 1], dtype=np.int32)
        out = farthest_point_sampling(cupy.asarray(pts), 150, cupy.asarray(start))
        assert isinstance(out, cupy.ndarray) and out.dtype == cupy.int32
        np.testing.assert_array_equal(
            cupy.asnumpy(out), oracles.farthest_point_sampling(pts, 150, start)
        )

    def test_errors(self):
        import cupy

        from physicsnemo_ops.cuda import farthest_point_sampling

        pts = cupy.zeros((10, 3), dtype=cupy.float32)
        with pytest.raises(ValueError, match="num_samples"):
            farthest_point_sampling(pts, 11)
        with pytest.raises(TypeError, match="float32"):
            farthest_point_sampling(pts.astype(cupy.float64), 2)
