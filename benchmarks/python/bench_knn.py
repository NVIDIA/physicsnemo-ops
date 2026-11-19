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

"""knn benchmarks: ours vs cuML NearestNeighbors (rbc, its best exact algo).

Layouts: uniform (MD box), surface (car-like shell), and grid2surface —
regular grid queries around a shell. refined and refined-wall are refined
shells (self-sampled and wall-distance queries) that run at every size except
smoke. The cuML peer skips cleanly when not installed. The CPU stream compares
against scipy's cKDTree.
"""

from __future__ import annotations

import _data as data
import pytest


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("case", data.KNN_CASES_SEL)
@pytest.mark.parametrize("k", data.KNN_KS)
@pytest.mark.parametrize("impl", ["pno", "cuml-rbc"])
def bench_forward(gpu_bench, impl, k, case):
    """Ours vs cuML at N = Q = ``data.KNN_N``."""
    import torch

    if impl != "pno" and case.startswith("refined"):
        pytest.skip("refined layouts guard our own regressions; no peer needed")
    pts_np, qry_np = data.make_knn_problem(case, data.KNN_N, data.KNN_N)

    if impl == "pno":
        from physicsnemo_ops.torch import knn

        points = torch.from_numpy(pts_np).cuda()
        queries = torch.from_numpy(qry_np).cuda()
        fn = lambda: knn(points, queries, k)
    else:
        cuml_neighbors = pytest.importorskip("cuml.neighbors")
        import cupy as cp

        pts_cp = cp.asarray(pts_np)
        qry_cp = cp.asarray(qry_np)

        def fn():
            nn = cuml_neighbors.NearestNeighbors(n_neighbors=k, algorithm="rbc")
            nn.fit(pts_cp)
            nn.kneighbors(qry_cp)

    gpu_bench(fn, group="knn/gpu")


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("case", data.KNN_BATCH_CASES, ids=lambda c: f"B{c[0]}-N{c[1]}-Q{c[2]}")
def bench_forward_batched(gpu_bench, case):
    """Independent clouds per batch element in one call (pno only)."""
    import torch
    from physicsnemo_ops.torch import knn

    batch, n, q = case
    pts_np, qry_np = data.make_knn_batch("surface", batch, n, q)
    k = data.KNN_BATCH_K
    points = torch.from_numpy(pts_np).cuda()
    queries = torch.from_numpy(qry_np).cuda()
    fn = lambda: knn(points, queries, k)
    gpu_bench(fn, group="knn/gpu")


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.skipif(not data.FULL, reason="large case: nightly / weekly tier")
@pytest.mark.skipif(data.NATIVE_SIZES, reason="8M-point case: backend size tier only")
def bench_forward_refined_large(gpu_bench):
    """Self kNN on an 8M-point refined shell."""
    import torch
    from physicsnemo_ops.torch import knn

    n = data.KNN_LARGE_N
    pts_np, qry_np = data.make_knn_problem("refined", n, n)
    points = torch.from_numpy(pts_np).cuda()
    queries = torch.from_numpy(qry_np).cuda()
    fn = lambda: knn(points, queries, data.KNN_LARGE_K)
    gpu_bench(fn, group="knn/gpu")


@pytest.mark.torch
@pytest.mark.parametrize("case", ["uniform", "surface"])
@pytest.mark.parametrize("impl", ["pno", "scipy-ckdtree"])
def bench_forward_cpu(benchmark, impl, case):
    """CPU path vs scipy cKDTree (all cores)."""
    import torch

    benchmark.group = "knn/cpu"
    n = data.KNN_CPU_N
    k = 8
    pts_np, qry_np = data.make_knn_problem(case, n, n)

    if impl == "pno":
        from physicsnemo_ops.torch import knn

        points = torch.from_numpy(pts_np)
        queries = torch.from_numpy(qry_np)
        fn = lambda: knn(points, queries, k)
    else:
        spatial = pytest.importorskip("scipy.spatial")

        # Build inside the timed body: pno also does all of its work per call.
        def fn():
            tree = spatial.cKDTree(pts_np)
            return tree.query(qry_np, k=k, workers=-1)

    fn()
    benchmark(fn)
