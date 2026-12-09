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

"""farthest_point_sampling: known answers, exact agreement of the native,
brute and grid implementations with the oracle across layouts, that the grid
kernel prunes, batches, CPU, repeats, and argument errors."""

from __future__ import annotations

import numpy as np
import pytest

from support import oracles


def surface(rng, n):
    """Unit sphere with a third of the points packed into a small patch."""
    v = rng.standard_normal((n, 3)).astype(np.float32)
    v[: n // 3] = v[: n // 3] * 0.15 + np.array([0.0, 0.0, 3.0], dtype=np.float32)
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)


LAYOUTS = {
    "uniform": lambda rng, n: rng.random((n, 3), dtype=np.float32),
    "surface": surface,
    "negative": lambda rng, n: (rng.random((n, 3)) * 20 - 10).astype(np.float32),
    "clustered": lambda rng, n: np.concatenate(
        [rng.standard_normal((n // 2, 3)) * 0.01, rng.standard_normal((n - n // 2, 3)) * 10]
    ).astype(np.float32),
    "plane": lambda rng, n: np.concatenate(
        [rng.random((n, 2), dtype=np.float32), np.zeros((n, 1), np.float32)], axis=1
    ),
    "duplicates": lambda rng, n: np.tile(rng.random((n // 2, 3), dtype=np.float32), (2, 1)),
}


def cloud(layout, n, seed=3):
    import torch

    return torch.from_numpy(LAYOUTS[layout](np.random.default_rng(seed), n))


@pytest.mark.torch
class TestFarthestPointSamplingCpu:
    def test_collinear(self):
        """On a line: from 0 gives [0, 8, 4]; from 4 gives [4, 0, 8]."""
        import torch
        from physicsnemo_ops.torch import farthest_point_sampling

        pts = torch.zeros(9, 3)
        pts[:, 0] = torch.arange(9)
        out = farthest_point_sampling(pts, 3)
        assert out.dtype == torch.int32
        assert out.tolist() == [0, 8, 4]
        assert farthest_point_sampling(pts, 3, torch.tensor(4, dtype=torch.int32)).tolist() == [
            4,
            0,
            8,
        ]

    def test_outlier_is_second(self):
        import torch
        from physicsnemo_ops.torch import farthest_point_sampling

        pts = torch.cat([0.01 * torch.rand(16, 3), torch.tensor([[100.0, 0.0, 0.0]])])
        assert farthest_point_sampling(pts, 2).tolist() == [0, 16]

    @pytest.mark.parametrize(
        ("n", "dim", "k"), [(5, 3, 5), (37, 1, 11), (200, 2, 64), (513, 4, 128)]
    )
    def test_matches_oracle(self, n, dim, k):
        import torch
        from physicsnemo_ops.torch import farthest_point_sampling

        pts = torch.rand(n, dim, generator=torch.Generator().manual_seed(n))
        out = farthest_point_sampling(pts, k)
        np.testing.assert_array_equal(out.numpy(), oracles.farthest_point_sampling(pts, k))
        assert out.unique().numel() == k

    def test_repeats_point_zero_when_points_run_out(self):
        import torch
        from physicsnemo_ops.torch import farthest_point_sampling

        pts = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
        assert farthest_point_sampling(pts, 4).tolist() == [0, 1, 0, 0]

    def test_batch_dims(self):
        import torch
        from physicsnemo_ops.torch import farthest_point_sampling

        pts = torch.rand(2, 3, 100, 3)
        out = farthest_point_sampling(pts, 10)
        assert out.shape == (2, 3, 10)
        assert torch.equal(out[1, 2], farthest_point_sampling(pts[1, 2], 10))

    def test_errors(self):
        import torch
        from physicsnemo_ops.torch import farthest_point_sampling

        pts = torch.rand(10, 3)
        with pytest.raises(ValueError, match="num_samples"):
            farthest_point_sampling(pts, 0)
        with pytest.raises(ValueError, match="num_samples"):
            farthest_point_sampling(pts, 11)
        with pytest.raises(TypeError, match="float32"):
            farthest_point_sampling(pts.double(), 2)
        with pytest.raises(ValueError, match="points"):
            farthest_point_sampling(pts[0], 1)
        # A view is accepted: the frontend copies it contiguous.
        assert farthest_point_sampling(torch.rand(3, 10).T, 2).shape == (2,)
        with pytest.raises(ValueError, match="start"):
            farthest_point_sampling(pts, 2, torch.zeros(1, dtype=torch.int32))
        with pytest.raises(TypeError, match="start"):
            farthest_point_sampling(pts, 2, torch.tensor(0.0))


@pytest.mark.gpu
@pytest.mark.torch
class TestFarthestPointSamplingTriton:
    @pytest.mark.parametrize("layout", list(LAYOUTS))
    def test_implementations_agree(self, layout):
        """Native, brute and grid return the oracle's indices exactly."""
        import torch
        from physicsnemo_ops.torch import _triton
        from physicsnemo_ops.torch.farthest_point_sampling import _native_impl

        if not _triton.available():
            pytest.skip("Triton not available")
        from physicsnemo_ops.torch._triton import farthest_point_sampling as kernels

        pts = cloud(layout, 12_000)
        k = 700
        start = torch.tensor([5_432], dtype=torch.int32)
        ref = torch.from_numpy(oracles.farthest_point_sampling(pts, k, start[0]))
        gpu = pts.cuda()
        st_gpu = start.cuda()
        assert torch.equal(_native_impl(gpu[None], k, st_gpu)[0].cpu(), ref)
        assert torch.equal(kernels.brute(gpu[None], k, st_gpu)[0].cpu(), ref)
        assert torch.equal(kernels.grid(gpu, k, st_gpu)[0].cpu(), ref)

    def test_grid_takes_every_point(self):
        """num_samples == N with duplicates: the tail repeats point 0."""
        import torch
        from physicsnemo_ops.torch import _triton

        if not _triton.available():
            pytest.skip("Triton not available")
        from physicsnemo_ops.torch._triton import farthest_point_sampling as kernels

        pts = cloud("duplicates", 9_000).cuda()
        out, _ = kernels.grid(pts, 9_000)
        assert torch.equal(out, kernels.brute(pts[None], 9_000)[0])
        assert out[:4_500].unique().numel() == 4_500
        assert not out[4_500:].any()

    @pytest.mark.parametrize("layout", ["uniform", "surface"])
    def test_grid_prunes(self, layout):
        """The grid kernel recomputes a small share of the distances.

        Guards the kernel's search radius: with a wrong one the indices are
        still right but every step walks the whole cloud.
        """
        from physicsnemo_ops.torch import _triton

        if not _triton.available():
            pytest.skip("Triton not available")
        from physicsnemo_ops.torch._triton import farthest_point_sampling as kernels

        n, k = 50_000, 2_000
        _, updates = kernels.grid(cloud(layout, n).cuda(), k)
        assert 0 < int(updates) < 0.15 * n * (k - 1)

    @pytest.mark.parametrize("n", [3_000, 10_000])  # brute kernel, grid kernel
    def test_public_function(self, n):
        import torch
        from physicsnemo_ops.torch import farthest_point_sampling

        pts = torch.stack([cloud("surface", n, seed=s) for s in range(3)]).cuda()
        start = torch.tensor([0, n // 2, n - 1], dtype=torch.int64, device="cuda")
        out = farthest_point_sampling(pts, 200, start)
        assert out.dtype == torch.int32 and out.shape == (3, 200)
        np.testing.assert_array_equal(
            out.cpu().numpy(), oracles.farthest_point_sampling(pts, 200, start)
        )
        assert torch.equal(out[1], farthest_point_sampling(pts[1], 200, start[1]))
        assert torch.equal(out, farthest_point_sampling(pts, 200, start))  # repeatable
        assert torch.equal(out.cpu(), farthest_point_sampling(pts.cpu(), 200, start.cpu()))

    def test_other_dimensions(self):
        import torch
        from physicsnemo_ops.torch import farthest_point_sampling

        for dim in (1, 2, 6):
            pts = torch.rand(2, 10_000, dim, generator=torch.Generator().manual_seed(dim))
            np.testing.assert_array_equal(
                farthest_point_sampling(pts.cuda(), 100).cpu().numpy(),
                oracles.farthest_point_sampling(pts, 100),
            )

    def test_non_finite_input_does_not_fault(self):
        """NaN / inf input is outside the contract, but must stay in bounds."""
        from physicsnemo_ops.torch import farthest_point_sampling

        pts = cloud("uniform", 10_000).cuda()
        pts[17, 1] = float("nan")
        pts[99, 0] = float("inf")
        out = farthest_point_sampling(pts, 50)
        assert out.shape == (50,)
        assert int(out.min()) >= 0 and int(out.max()) < 10_000

    def test_compile_and_vmap(self):
        import torch
        from physicsnemo_ops.torch import farthest_point_sampling

        pts = cloud("uniform", 2_000).cuda().reshape(4, 500, 3)
        ref = farthest_point_sampling(pts, 30)
        compiled = torch.compile(lambda p: farthest_point_sampling(p, 30), fullgraph=True)
        assert torch.equal(compiled(pts), ref)
        assert torch.equal(torch.vmap(lambda p: farthest_point_sampling(p, 30))(pts), ref)
