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

"""radius_search_csr on the PyTorch frontend: exact hit-set parity on CPU and
CUDA, batched flat indices, segment_csr composition, empty/NaN edges, and
validation errors."""

from __future__ import annotations

import numpy as np
import pytest

from support.radius_ref import assert_csr_matches_reference


@pytest.mark.torch
class TestRadiusSearchCsrCpu:
    def test_unbatched_and_batched(self):
        import torch
        from physicsnemo_ops.torch import radius_search_csr

        rng = np.random.default_rng(7)
        pts = torch.from_numpy(rng.random((600, 3), dtype=np.float32))
        qry = torch.from_numpy(rng.random((120, 3), dtype=np.float32))
        idx, off = radius_search_csr(pts, qry, 0.2)
        assert_csr_matches_reference(pts, qry, idx, off, 0.2)

        pts_b = torch.from_numpy(rng.random((3, 300, 3), dtype=np.float32))
        qry_b = torch.from_numpy(rng.random((3, 50, 3), dtype=np.float32))
        idx_b, off_b = radius_search_csr(pts_b, qry_b, 0.25)
        assert_csr_matches_reference(pts_b, qry_b, idx_b, off_b, 0.25)

    def test_boundary_and_empty_and_non_finite(self):
        import torch
        from physicsnemo_ops.torch import radius_search_csr

        pts = torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [float("nan"), 0.0, 0.0], [2.0, 0.0, 0.0]],
            dtype=torch.float32,
        )
        qry = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [float("inf"), 0.0, 0.0]])
        idx, off = radius_search_csr(pts, qry, 1.0)
        assert off.tolist() == [0, 2, 2, 2]
        assert set(idx.tolist()) == {0, 1}

        idx0, off0 = radius_search_csr(pts[:0], qry, 1.0)
        assert idx0.numel() == 0 and off0.tolist() == [0, 0, 0, 0]

    def test_total_that_overflows_int32_is_rejected(self):
        """An int32 prefix sum that wrapped shows as a decrease in the offsets."""
        import torch
        from physicsnemo_ops.torch._radius_search_native import total_hits

        assert total_hits(torch.tensor([0, 3, 3, 7], dtype=torch.int32)) == 7
        wrapped = torch.tensor([0, 2_000_000_000, -294_967_296, 5], dtype=torch.int32)
        with pytest.raises(OverflowError, match="neighbors"):
            total_hits(wrapped)

    def test_errors(self):
        import torch
        from physicsnemo_ops.torch import radius_search_csr

        pts = torch.rand(10, 3)
        qry = torch.rand(5, 3)
        with pytest.raises(ValueError, match="radius"):
            radius_search_csr(pts, qry, 0.0)
        with pytest.raises(ValueError, match="radius"):
            radius_search_csr(pts, qry, float("nan"))
        with pytest.raises(TypeError, match="float32"):
            radius_search_csr(pts.double(), qry.double(), 0.5)
        with pytest.raises(ValueError, match="rank"):
            radius_search_csr(pts[None], qry, 0.5)


@pytest.mark.gpu
@pytest.mark.torch
class TestRadiusSearchCsrCuda:
    @pytest.mark.parametrize("batched", [False, True])
    def test_matches_reference_and_segment_csr(self, batched):
        import torch
        from physicsnemo_ops.torch import radius_search_csr, segment_csr

        rng = np.random.default_rng(11 if batched else 12)
        shape_p = (3, 4_000, 3) if batched else (8_000, 3)
        shape_q = (3, 600, 3) if batched else (1_000, 3)
        pts = torch.from_numpy(rng.random(shape_p, dtype=np.float32)).cuda()
        qry = torch.from_numpy(rng.random(shape_q, dtype=np.float32)).cuda()
        idx, off = radius_search_csr(pts, qry, 0.12)
        assert_csr_matches_reference(pts, qry, idx, off, 0.12)

        # Flat indices compose directly with points.reshape(-1, 3) and segment_csr.
        vals = pts.reshape(-1, 3)[idx]
        means = segment_csr(vals, off, reduce="mean")
        assert means.shape == (qry.reshape(-1, 3).shape[0], 3)
        assert torch.isfinite(means).all()

    def test_zero_hits_on_cuda(self):
        import torch
        from physicsnemo_ops.torch import radius_search_csr

        pts = torch.zeros(100, 3, device="cuda")
        qry = torch.full((20, 3), 10.0, device="cuda")
        idx, off = radius_search_csr(pts, qry, 0.5)
        assert idx.numel() == 0
        assert off.shape == (21,) and not off.any()
