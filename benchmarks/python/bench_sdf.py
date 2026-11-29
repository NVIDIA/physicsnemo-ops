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

"""sdf benchmarks.

Three timings per case: the structure build (paid once per mesh), the query
on a prebuilt structure (what a build-once caller pays per point set), and the
one-shot build + query per call. Meshes are car-like superellipsoids; query
sets are regular grids, a scattered sample, and 200k mixed points.
"""

from __future__ import annotations

import _data as data
import pytest


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("mesh", data.SDF_MESHES_SEL)
def bench_build(gpu_bench, mesh):
    """Structure build."""
    import torch

    v_np, f_np = data.make_sdf_mesh(mesh)
    from physicsnemo_ops.torch import sdf_build

    v, f = torch.from_numpy(v_np).cuda(), torch.from_numpy(f_np).cuda()
    gpu_bench(lambda: sdf_build(v, f), group="sdf/build", peak_mem=True)


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("mesh", data.SDF_MESHES_SEL)
@pytest.mark.parametrize("queries", data.SDF_QUERIES_SEL)
@pytest.mark.parametrize("sign", data.SDF_SIGNS)
def bench_query(gpu_bench, sign, queries, mesh):
    """Query on a prebuilt structure (the build-once caller's per-call cost)."""
    import torch

    v_np, f_np = data.make_sdf_mesh(mesh)
    q_np = data.make_sdf_queries(queries)
    from physicsnemo_ops.torch import sdf_build, sdf_query

    st = sdf_build(torch.from_numpy(v_np).cuda(), torch.from_numpy(f_np).cuda())
    q = torch.from_numpy(q_np).cuda()
    gpu_bench(lambda: sdf_query(st, q, sign=sign), group="sdf/query", peak_mem=True)


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("mesh", data.SDF_MESHES_SEL)
@pytest.mark.parametrize("queries", data.SDF_QUERIES_SEL)
@pytest.mark.parametrize("sign", data.SDF_SIGNS)
def bench_one_shot(gpu_bench, sign, queries, mesh):
    """Build + query per call."""
    import torch

    v_np, f_np = data.make_sdf_mesh(mesh)
    q_np = data.make_sdf_queries(queries)
    from physicsnemo_ops.torch import signed_distance_field

    v, f = torch.from_numpy(v_np).cuda(), torch.from_numpy(f_np).cuda()
    q = torch.from_numpy(q_np).cuda()
    gpu_bench(
        lambda: signed_distance_field(v, f, q, sign=sign), group="sdf/one-shot", peak_mem=True
    )


@pytest.mark.torch
def bench_query_cpu(benchmark):
    """CPU: query a prebuilt structure on a small car mesh."""
    import torch
    from physicsnemo_ops.torch import sdf_build, sdf_query

    benchmark.group = "sdf/cpu"
    v_np, f_np = data._sdf_meshes().make_car_mesh(4)
    q_np = data.make_sdf_queries("scatter8k")
    st = sdf_build(torch.from_numpy(v_np), torch.from_numpy(f_np))
    q = torch.from_numpy(q_np)
    fn = lambda: sdf_query(st, q)
    fn()
    benchmark(fn)
