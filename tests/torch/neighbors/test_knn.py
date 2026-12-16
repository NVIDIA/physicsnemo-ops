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

"""knn: exact parity vs the torch oracle across spatial layouts and k, N<k
padding, run-to-run determinism, CPU/CUDA parity, compile, vmap, batches,
and argument errors."""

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
@pytest.mark.torch
class TestKnnTorch:
    @pytest.mark.parametrize("layout", list(LAYOUTS))
    @pytest.mark.parametrize("k", [1, 4, 8, 32, 50, 128])
    def test_exact_parity(self, layout, k):
        import torch
        from physicsnemo_ops.torch import knn

        pts_np, qry_np = make_case(layout)
        idx, d2 = knn(torch.from_numpy(pts_np).cuda(), torch.from_numpy(qry_np).cuda(), k)
        check_exact(pts_np, qry_np, idx.cpu().numpy(), d2.cpu().numpy(), k)

    def test_grid_queries_around_surface(self):
        """Regular-grid queries over a box larger than the surface."""
        import torch
        from physicsnemo_ops.torch import knn

        rng = np.random.default_rng(0)
        pts_np = surface(rng, 30_000)
        ax = np.linspace(-8, 8, 25, dtype=np.float32)
        qry_np = np.ascontiguousarray(
            np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
        )
        idx, d2 = knn(torch.from_numpy(pts_np).cuda(), torch.from_numpy(qry_np).cuda(), 8)
        check_exact(pts_np, qry_np, idx.cpu().numpy(), d2.cpu().numpy(), 8)

    def test_n_smaller_than_k_pads(self):
        import torch
        from physicsnemo_ops.torch import knn

        pts_np, qry_np = make_case("uniform", n=5, q=100)
        idx, d2 = knn(torch.from_numpy(pts_np).cuda(), torch.from_numpy(qry_np).cuda(), 8)
        check_exact(pts_np, qry_np, idx.cpu().numpy(), d2.cpu().numpy(), 8)

    def test_deterministic_repeat(self):
        import torch
        from physicsnemo_ops.torch import knn

        pts_np, qry_np = make_case("clustered")
        pts, qry = torch.from_numpy(pts_np).cuda(), torch.from_numpy(qry_np).cuda()
        a_idx, a_d = knn(pts, qry, 8)
        b_idx, b_d = knn(pts, qry, 8)
        assert torch.equal(a_idx, b_idx)
        assert torch.equal(a_d, b_d)

    def test_cpu_matches_cuda(self):
        import torch
        from physicsnemo_ops.torch import knn

        pts_np, qry_np = make_case("surface", n=5_000, q=1_000)
        gi, gd = knn(torch.from_numpy(pts_np).cuda(), torch.from_numpy(qry_np).cuda(), 8)
        ci, cd = knn(torch.from_numpy(pts_np), torch.from_numpy(qry_np), 8)
        assert torch.equal(gi.cpu(), ci)
        torch.testing.assert_close(gd.cpu(), cd)

    def test_compile(self):
        import torch
        from physicsnemo_ops.torch import knn

        pts_np, qry_np = make_case("uniform", n=2_000, q=500)
        pts, qry = torch.from_numpy(pts_np).cuda(), torch.from_numpy(qry_np).cuda()
        fn = torch.compile(lambda p, q: knn(p, q, 4)[1], fullgraph=True)
        torch.testing.assert_close(fn(pts, qry), knn(pts, qry, 4)[1])

    def test_side_stream(self):
        import torch
        from physicsnemo_ops.torch import knn

        pts_np, qry_np = make_case("uniform", n=100_000, q=50_000)
        pts, qry = torch.from_numpy(pts_np).cuda(), torch.from_numpy(qry_np).cuda()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            idx, d2 = knn(pts * 1, qry, 8)
        stream.synchronize()
        check_exact(pts_np, qry_np, idx.cpu().numpy(), d2.cpu().numpy(), 8)

    def test_errors(self):
        import torch
        from physicsnemo_ops.torch import knn

        pts = torch.rand(10, 3, device="cuda")
        with pytest.raises(ValueError, match="k must be"):
            knn(pts, pts, 0)
        with pytest.raises(TypeError, match="float32"):
            knn(pts.double(), pts, 4)
        with pytest.raises(ValueError, match="N, D"):
            knn(torch.rand(10, 2, device="cuda"), pts, 4)
        with pytest.raises(ValueError, match="batch shape"):
            knn(torch.rand(2, 10, 3, device="cuda"), torch.rand(3, 10, 3, device="cuda"), 4)

    def _batched_case(self, n=3_000, q=700, seed=1):
        """Three different layouts stacked along a leading batch dim."""
        rng = np.random.default_rng(seed)
        layouts = ["uniform", "surface", "clustered"]
        pts_np = np.stack([LAYOUTS[lay](rng, n) for lay in layouts])
        qry_np = np.stack([LAYOUTS[lay](rng, q) for lay in layouts])
        return pts_np, qry_np

    def test_batched_matches_per_cloud(self):
        import torch
        from physicsnemo_ops.torch import knn

        pts_np, qry_np = self._batched_case()
        pts, qry = torch.from_numpy(pts_np).cuda(), torch.from_numpy(qry_np).cuda()
        idx, d2 = knn(pts, qry, 8)
        assert idx.shape == (3, 700, 8) and d2.shape == (3, 700, 8)
        for b in range(3):
            ref_idx, ref_d2 = knn(pts[b], qry[b], 8)
            assert torch.equal(idx[b], ref_idx)
            assert torch.equal(d2[b], ref_d2)
            check_exact(pts_np[b], qry_np[b], idx[b].cpu().numpy(), d2[b].cpu().numpy(), 8)

    def test_batched_multi_dim_and_padding(self):
        """Two leading dims; N < k pads every cloud independently."""
        import torch
        from physicsnemo_ops.torch import knn

        rng = np.random.default_rng(2)
        pts_np = rng.random((2, 2, 5, 3), dtype=np.float32)
        qry_np = rng.random((2, 2, 40, 3), dtype=np.float32)
        idx, d2 = knn(torch.from_numpy(pts_np).cuda(), torch.from_numpy(qry_np).cuda(), 8)
        assert idx.shape == (2, 2, 40, 8)
        for i in range(2):
            for j in range(2):
                check_exact(
                    pts_np[i, j], qry_np[i, j], idx[i, j].cpu().numpy(), d2[i, j].cpu().numpy(), 8
                )

    def test_batched_noncontiguous_inputs(self):
        import torch
        from physicsnemo_ops.torch import knn

        pts_np, qry_np = self._batched_case()
        pts = torch.from_numpy(pts_np).cuda().transpose(0, 1)  # [n, 3(batch), 3]
        qry = torch.from_numpy(qry_np).cuda().transpose(0, 1)
        idx, d2 = knn(pts.transpose(0, 1), qry.transpose(0, 1), 4)
        ref_idx, ref_d2 = knn(torch.from_numpy(pts_np).cuda(), torch.from_numpy(qry_np).cuda(), 4)
        assert torch.equal(idx, ref_idx) and torch.equal(d2, ref_d2)

    @pytest.mark.parametrize("in_dims", [(0, 0), (None, 0), (0, None), (1, 0)])
    def test_vmap_matches_loop(self, in_dims):
        import torch
        from physicsnemo_ops.torch import knn

        pts_np, qry_np = self._batched_case()
        pts, qry = torch.from_numpy(pts_np).cuda(), torch.from_numpy(qry_np).cuda()
        p_arg = pts[0] if in_dims[0] is None else (pts.movedim(0, 1) if in_dims[0] == 1 else pts)
        q_arg = qry[0] if in_dims[1] is None else qry
        idx, d2 = torch.vmap(lambda p, q: knn(p, q, 8), in_dims=in_dims)(p_arg, q_arg)
        for b in range(3):
            pb = pts[0] if in_dims[0] is None else pts[b]
            qb = qry[0] if in_dims[1] is None else qry[b]
            ref_idx, ref_d2 = knn(pb, qb, 8)
            assert torch.equal(idx[b], ref_idx)
            assert torch.equal(d2[b], ref_d2)

    def test_compile_batched(self):
        import torch
        from physicsnemo_ops.torch import knn

        pts_np, qry_np = self._batched_case(n=1_500, q=300)
        pts, qry = torch.from_numpy(pts_np).cuda(), torch.from_numpy(qry_np).cuda()
        fn = torch.compile(lambda p, q: knn(p, q, 4), fullgraph=True)
        got = fn(pts, qry)
        ref = knn(pts, qry, 4)
        assert torch.equal(got[0], ref[0]) and torch.equal(got[1], ref[1])

    def test_cpu_batched_matches_cuda(self):
        import torch
        from physicsnemo_ops.torch import knn

        pts_np, qry_np = self._batched_case(n=2_000, q=400)
        gi, gd = knn(torch.from_numpy(pts_np).cuda(), torch.from_numpy(qry_np).cuda(), 8)
        ci, cd = knn(torch.from_numpy(pts_np), torch.from_numpy(qry_np), 8)
        assert ci.shape == (3, 400, 8)
        assert torch.equal(gi.cpu(), ci)
        torch.testing.assert_close(gd.cpu(), cd)


class TestKnnCpuOnly:
    """CPU path needs no GPU; un-marked so GPU-less runs include it."""

    @pytest.mark.torch
    def test_cpu_exact(self):
        import torch
        from physicsnemo_ops.torch import knn

        pts_np, qry_np = make_case("negative", n=3_000, q=500)
        idx, d2 = knn(torch.from_numpy(pts_np), torch.from_numpy(qry_np), 8)
        check_exact(pts_np, qry_np, idx.numpy(), d2.numpy(), 8)

    @pytest.mark.torch
    def test_cpu_errors(self):
        """The op definition's checks are the torch frontend's checks."""
        import torch
        from physicsnemo_ops._core.array import CPU_DEVICE, ArraySpec
        from physicsnemo_ops._core.dtypes import DType
        from physicsnemo_ops.ops.knn import KNN
        from physicsnemo_ops.torch import knn

        pts = torch.rand(10, 3)
        with pytest.raises(ValueError, match="k must be"):
            knn(pts, pts, 0)
        with pytest.raises(TypeError, match="float32"):
            knn(pts.double(), pts, 4)
        with pytest.raises(ValueError, match="N, D"):
            knn(torch.rand(10, 2), pts, 4)
        with pytest.raises(ValueError, match="batch shape"):
            knn(torch.rand(2, 10, 3), torch.rand(3, 10, 3), 4)
        host = ArraySpec((10, 3), DType.FLOAT32, None, CPU_DEVICE)
        with pytest.raises(ValueError, match="same device"):
            KNN.validate(host, ArraySpec((10, 3), DType.FLOAT32, None, 0), 4)
        with pytest.raises(TypeError, match="k must be"):
            KNN.validate(host, host, 4.0)

    @pytest.mark.torch
    @pytest.mark.parametrize("n", [1_000, 5_000])
    def test_cpu_non_finite_points_never_match(self, n):
        """Same contract as CUDA: inf/NaN points never match, pad with -1/+inf."""
        import torch
        from physicsnemo_ops.torch import knn

        pts_np, qry_np = make_case("uniform", n=n, q=300)
        dirty = pts_np.copy()
        dirty[::5, 0] = np.inf
        dirty[1::5, 1] = -np.inf
        dirty[2::5, 2] = np.nan
        keep = np.isfinite(dirty).all(1)
        idx, d2 = knn(torch.from_numpy(dirty), torch.from_numpy(qry_np), 8)
        idx, d2 = idx.numpy(), d2.numpy()
        assert keep[idx].all() and np.isfinite(d2).all()
        ref_idx, ref_d2 = knn(
            torch.from_numpy(np.ascontiguousarray(dirty[keep])), torch.from_numpy(qry_np), 8
        )
        np.testing.assert_array_equal(np.flatnonzero(keep)[ref_idx.numpy()], idx)
        np.testing.assert_array_equal(ref_d2.numpy(), d2)

        few = np.full((n, 3), np.inf, dtype=np.float32)
        few[:3] = pts_np[:3]
        idx, d2 = knn(torch.from_numpy(few), torch.from_numpy(qry_np), 8)
        assert (idx.numpy()[:, 3:] == -1).all() and np.isinf(d2.numpy()[:, 3:]).all()
        assert set(idx.numpy()[:, :3].ravel().tolist()) <= {0, 1, 2}


@pytest.mark.torch
class TestKnnDimensions:
    """D < 3 zero-pads to 3D (hitting Triton/backend); D > 3 routes to native cdist."""

    @pytest.mark.parametrize("dim", [1, 2, 4, 8])
    @pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
    def test_nd_matches_cdist(self, dim, device):
        import torch
        from physicsnemo_ops.torch import knn

        gen = torch.Generator().manual_seed(dim)
        # Use N > 2048 on CUDA for D < 3 so the Triton grid path is exercised too.
        n = 2500 if (device == "cuda" and dim < 3) else 128
        pts = torch.randn(n, dim, generator=gen, dtype=torch.float32).to(device)
        qry = torch.randn(64, dim, generator=gen, dtype=torch.float32).to(device)
        k = 5

        idx, d2 = knn(pts, qry, k)
        ref_d2, ref_idx = torch.topk(
            torch.cdist(qry, pts, p=2.0, compute_mode="donot_use_mm_for_euclid_dist").square(),
            k=k,
            dim=-1,
            largest=False,
            sorted=True,
        )
        assert idx.dtype == torch.int32 and d2.dtype == torch.float32
        assert torch.equal(idx, ref_idx.to(torch.int32))
        torch.testing.assert_close(d2, ref_d2, atol=1e-5, rtol=1e-5)

    def test_mismatched_dims_rejected(self):
        import torch
        from physicsnemo_ops.torch import knn

        with pytest.raises(ValueError, match="expected points"):
            knn(torch.randn(10, 2), torch.randn(5, 3), 2)
