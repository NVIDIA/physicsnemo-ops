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

"""``scatter`` min / max benchmarks vs torch-native scatter_reduce_."""

from __future__ import annotations

import functools

import _data as data
import pytest

IMPLS = ["pno", "torch-native"]
OPS = ["min", "max"]


def _torch_fn(impl, op, device, shape, ids):
    import torch

    arr, seg, s = data.make_problem(shape, ids, "float32")
    x = torch.from_numpy(arr).to(device)
    i = torch.from_numpy(seg).to(device)
    if impl == "pno":
        import physicsnemo_ops.torch as pno_torch

        fn = functools.partial(pno_torch.scatter, reduce=op)
        return lambda: fn(x, i, s)

    reduce_name = {"min": "amin", "max": "amax"}[op]

    def native():
        out = torch.zeros((s, x.shape[1]), dtype=x.dtype, device=device)
        return out.scatter_reduce_(
            0, i.unsqueeze(1).expand_as(x), x, reduce=reduce_name, include_self=False
        )

    return native


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("ids", ["spread", "zipf"])
@pytest.mark.parametrize("shape", data.SEGMENT_SHAPES)
@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("impl", IMPLS)
def bench_forward(gpu_bench, impl, op, shape, ids):
    gpu_bench(_torch_fn(impl, op, "cuda", shape, ids), group="segment_reduce/gpu")


@pytest.mark.torch
@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("impl", IMPLS)
def bench_forward_cpu(benchmark, impl, op):
    benchmark.group = "segment_reduce/cpu"
    fn = _torch_fn(impl, op, "cpu", "1e6x8", "spread")
    fn()
    benchmark(fn)
