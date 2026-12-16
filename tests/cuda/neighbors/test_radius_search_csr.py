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

"""radius_search_csr on CuPy arrays."""

from __future__ import annotations

import numpy as np
import pytest

from support.radius_ref import assert_csr_matches_reference


@pytest.mark.gpu
@pytest.mark.cupy
class TestRadiusSearchCsrCupy:
    @pytest.mark.parametrize("batched", [False, True])
    def test_matches_reference(self, batched):
        import cupy

        from physicsnemo_ops.cuda import radius_search_csr

        rng = np.random.default_rng(21 if batched else 22)
        pts = rng.random((2, 1_500, 3) if batched else (2_000, 3), dtype=np.float32)
        qry = rng.random((2, 200, 3) if batched else (300, 3), dtype=np.float32)
        idx, off = radius_search_csr(cupy.asarray(pts), cupy.asarray(qry), 0.18)
        assert isinstance(idx, cupy.ndarray) and isinstance(off, cupy.ndarray)
        assert_csr_matches_reference(pts, qry, cupy.asnumpy(idx), cupy.asnumpy(off), 0.18)
