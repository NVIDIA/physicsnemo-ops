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

"""farthest_point_sampling benchmarks (no peer library).

Single clouds from a few thousand points (the brute kernel) up to remeshing
sizes (the grid kernel), and a batch of small clouds in one call.
"""

from __future__ import annotations

import _data as data
import pytest


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("case", data.FPS_CASES, ids=lambda c: f"{c[0]}-N{c[1]}-K{c[2]}")
def bench_forward(gpu_bench, case):
    """One cloud per call."""
    import torch
    from physicsnemo_ops.torch import farthest_point_sampling

    layout, n, k = case
    points = torch.from_numpy(data.make_fps_cloud(layout, n)[0]).cuda()
    gpu_bench(lambda: farthest_point_sampling(points, k), group="farthest_point_sampling/gpu")


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("case", data.FPS_BATCH_CASES, ids=lambda c: f"B{c[0]}-N{c[1]}-K{c[2]}")
def bench_forward_batched(gpu_bench, case):
    """Independent clouds per batch element in one call."""
    import torch
    from physicsnemo_ops.torch import farthest_point_sampling

    batch, n, k = case
    points = torch.from_numpy(data.make_fps_cloud("uniform", n, batch)).cuda()
    gpu_bench(lambda: farthest_point_sampling(points, k), group="farthest_point_sampling/gpu")
