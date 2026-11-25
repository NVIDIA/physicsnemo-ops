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

"""unique_rows / lookup_rows benchmarks vs their torch-native patterns.

Baselines: torch.unique(dim=0) for dedup, and the sort-based membership
pattern for lookup.

The 6M x 2 edge-tuple case is shaped like mesh edge deduplication, where
torch.unique's output sizing forces a device-to-host sync. The pno-notrim
impl is the default fixed-shape mode, which does not synchronize; pno passes
``trim=True``.
"""

from __future__ import annotations

import _data as data
import pytest

UNIQUE_IMPLS = ["pno", "pno-notrim", "torch-native"]


def _unique_fn(impl, device, case):
    import torch

    rows_np, bound = data.make_rows(case)
    rows = torch.from_numpy(rows_np).to(device)

    if impl == "pno":
        from physicsnemo_ops.torch import unique_rows

        return lambda: unique_rows(rows, bound, return_inverse=True, return_counts=True, trim=True)
    if impl == "pno-notrim":
        from physicsnemo_ops.torch import unique_rows

        return lambda: unique_rows(rows, bound, return_inverse=True, return_counts=True)
    return lambda: torch.unique(rows, dim=0, return_inverse=True, return_counts=True)


def _lookup_fn(impl, device, case):
    import torch

    rows_np, bound = data.make_rows(case)
    reference = torch.unique(torch.from_numpy(rows_np).to(device), dim=0)
    queries = torch.from_numpy(data.make_rows(case, seed=1)[0]).to(device)

    if impl == "pno":
        from physicsnemo_ops.torch import lookup_rows

        return lambda: lookup_rows(reference, queries, bound)

    # Sort-based membership: pack keys, sort the reference, searchsorted,
    # verify equality.
    def sort_based():
        ref_key = reference[:, 0] * bound + reference[:, 1]
        qry_key = queries[:, 0] * bound + queries[:, 1]
        sorted_key, order = torch.sort(ref_key)
        pos = torch.searchsorted(sorted_key, qry_key).clamp(max=sorted_key.shape[0] - 1)
        hit = sorted_key[pos] == qry_key
        return torch.where(hit, order[pos], torch.full_like(pos, -1))

    return sort_based


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("case", data.UNIQUE_CASES_SEL)
@pytest.mark.parametrize("impl", UNIQUE_IMPLS)
def bench_unique(gpu_bench, impl, case):
    gpu_bench(_unique_fn(impl, "cuda", case), group="unique_rows/gpu")


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("case", ["6e6x2-edges"])
@pytest.mark.parametrize("impl", ["pno", "torch-sort"])
def bench_lookup(gpu_bench, impl, case):
    gpu_bench(_lookup_fn(impl, "cuda", case), group="lookup_rows/gpu")


@pytest.mark.torch
@pytest.mark.parametrize("case", data.UNIQUE_CPU_CASES)
@pytest.mark.parametrize("impl", UNIQUE_IMPLS)
def bench_unique_cpu(benchmark, impl, case):
    benchmark.group = "unique_rows/cpu"
    fn = _unique_fn(impl, "cpu", case)
    fn()
    benchmark(fn)


@pytest.mark.torch
@pytest.mark.parametrize("case", data.UNIQUE_CPU_CASES)
@pytest.mark.parametrize("impl", ["pno", "torch-sort"])
def bench_lookup_cpu(benchmark, impl, case):
    benchmark.group = "lookup_rows/cpu"
    fn = _lookup_fn(impl, "cpu", case)
    fn()
    benchmark(fn)
