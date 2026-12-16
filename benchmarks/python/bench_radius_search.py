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

"""Capped radius-search benchmarks: ours versus torch.cdist."""

from __future__ import annotations

import _data as data
import pytest

IMPLS = ["pno", "torch-native"]


def _torch_native(points, queries, radius, max_neighbors):
    """Brute-force fixed-shape baseline with the same indices/counts contract."""
    import torch

    distances = torch.cdist(queries, points, compute_mode="donot_use_mm_for_euclid_dist")
    take = min(points.shape[1], max_neighbors)
    values, indices = torch.topk(distances, take, dim=-1, largest=False)
    valid = values <= radius
    counts = valid.sum(dim=-1, dtype=torch.int32)
    indices = torch.where(valid, indices, 0).to(torch.int32)
    if take < max_neighbors:
        indices = torch.nn.functional.pad(indices, (0, max_neighbors - take), value=0)
    return indices, counts


def _torch_fn(impl, device, case, sample="points"):
    import torch

    num_points, _num_queries, radius, max_neighbors, _layout = data.RADIUS_CASES[case]
    if impl == "torch-native" and num_points >= 100_000:
        pytest.skip("cdist baseline exceeds practical device memory")
    if impl == "torch-native" and num_points > 4096 and not data.FULL:
        pytest.skip("brute-force cdist baseline is seconds/call; full mode only")
    pts_np, qry_np = data.make_radius_problem(case)
    points = torch.from_numpy(pts_np).to(device)[None]
    queries = torch.from_numpy(qry_np).to(device)[None]
    if impl == "pno":
        from physicsnemo_ops.torch import radius_search

        return lambda: radius_search(points, queries, radius, max_neighbors, sample=sample)
    return lambda: _torch_native(points, queries, radius, max_neighbors)


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("case", data.RADIUS_CASES_SEL)
@pytest.mark.parametrize("impl", IMPLS)
def bench_forward(gpu_bench, impl, case):
    gpu_bench(_torch_fn(impl, "cuda", case), group="radius_search/gpu", peak_mem=True)


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.skipif(not data.FULL, reason="sample-mode variants run in the full tier only")
@pytest.mark.parametrize("case", list(data.RADIUS_SAMPLE_CASES))
def bench_forward_sample(gpu_bench, case):
    """Non-default sample mode with more than K neighbors per query (pno only)."""
    base_case, sample = data.RADIUS_SAMPLE_CASES[case]
    gpu_bench(_torch_fn("pno", "cuda", base_case, sample), group="radius_search/gpu", peak_mem=True)


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("impl", IMPLS)
def bench_latency_small(gpu_bench, impl):
    """Measure synced end-to-end latency of a tiny call."""
    import torch

    points = torch.rand(1, 1024, 3, device="cuda")
    queries = torch.rand(1, 128, 3, device="cuda")
    if impl == "pno":
        from physicsnemo_ops.torch import radius_search

        fn = lambda: radius_search(points, queries, 0.05, 16)
    else:
        fn = lambda: _torch_native(points, queries, 0.05, 16)
    gpu_bench(fn, group="radius_search/latency-small", kernel_median=False)


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("case", data.RADIUS_CASES_SEL)
def bench_csr_forward(gpu_bench, case):
    """Unbounded CSR radius search on the same layouts (pno only)."""
    import torch
    from physicsnemo_ops.torch import radius_search_csr

    _num_points, _num_queries, radius, _max_neighbors, _layout = data.RADIUS_CASES[case]
    pts_np, qry_np = data.make_radius_problem(case)
    points = torch.from_numpy(pts_np).cuda()[None]
    queries = torch.from_numpy(qry_np).cuda()[None]
    gpu_bench(lambda: radius_search_csr(points, queries, radius), group="radius_search_csr/gpu")


@pytest.mark.torch
@pytest.mark.parametrize("case", data.RADIUS_CPU_CASES)
@pytest.mark.parametrize("impl", IMPLS)
def bench_forward_cpu(benchmark, impl, case):
    """CPU path: only small cases run here."""
    benchmark.group = "radius_search/cpu"
    fn = _torch_fn(impl, "cpu", case)
    fn()
    benchmark(fn)
