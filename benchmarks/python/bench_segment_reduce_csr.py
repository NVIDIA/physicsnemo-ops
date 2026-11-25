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

"""CSR segment reductions: ours vs torch_scatter and a torch composite.

Profiles span several segment-length distributions: mesh valence (~6),
radius-search capped neighborhoods (~32), and a skewed one-huge-segment tail.
The optional torch_scatter peer skips cleanly when not installed.
"""

from __future__ import annotations

import functools

import _data as data
import pytest

IMPLS = ["pno", "torch_scatter", "torch-composite"]


def _torch_fn(impl, op, device, case):
    import torch

    values_np, offsets_np = data.make_csr_problem(case, "float32")
    values = torch.from_numpy(values_np).to(device)
    offsets = torch.from_numpy(offsets_np).to(device)

    if impl == "pno":
        import physicsnemo_ops.torch as pno_torch

        fn = functools.partial(pno_torch.segment_csr, reduce=op)
        return lambda: fn(values, offsets)
    if impl == "torch_scatter":
        segment_csr = pytest.importorskip("torch_scatter").segment_csr
        if op == "var":
            # torch_scatter has no var: the physicsnemo two-pass pattern.
            def var():
                mean = segment_csr(values, offsets, reduce="mean")
                meansq = segment_csr(values**2, offsets, reduce="mean")
                return meansq - mean**2

            return var
        return lambda: segment_csr(values, offsets, reduce=op)

    # torch-composite: what a no-dependency implementation costs
    counts = offsets.diff()
    ids = torch.repeat_interleave(torch.arange(counts.shape[0], device=device), counts)
    num_segments = counts.shape[0]
    reduce_name = {"sum": "sum", "mean": "mean", "min": "amin", "var": None}[op]

    def composite():
        if op == "var":
            denom = counts.clamp(min=1).unsqueeze(1).float()
            total = torch.zeros((num_segments, values.shape[1]), device=device).index_add_(
                0, ids, values
            )
            totalsq = torch.zeros((num_segments, values.shape[1]), device=device).index_add_(
                0, ids, values**2
            )
            mean = total / denom
            return totalsq / denom - mean * mean
        out = torch.zeros((num_segments, values.shape[1]), device=device)
        return out.scatter_reduce_(
            0, ids.unsqueeze(1).expand_as(values), values, reduce=reduce_name, include_self=False
        )

    return composite


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("case", data.CSR_CASES_SEL)
@pytest.mark.parametrize("op", data.CSR_OPS_SEL)
@pytest.mark.parametrize("impl", IMPLS)
def bench_forward(gpu_bench, impl, op, case):
    gpu_bench(_torch_fn(impl, op, "cuda", case), group="segment_reduce_csr/gpu")


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("case", ["6e6x3-valence6"])
@pytest.mark.parametrize("op", ["mean", "min"])
@pytest.mark.parametrize("impl", ["pno", "torch_scatter"])
def bench_backward(gpu_bench, impl, op, case):
    """Backward pass: ours vs torch_scatter's."""
    import torch

    values_np, offsets_np = data.make_csr_problem(case, "float32")
    values = torch.from_numpy(values_np).cuda().requires_grad_(True)
    offsets = torch.from_numpy(offsets_np).cuda()

    if impl == "pno":
        import physicsnemo_ops.torch as pno_torch

        fwd = functools.partial(pno_torch.segment_csr, reduce=op)
        out = fwd(values, offsets)
    else:
        segment_csr = pytest.importorskip("torch_scatter").segment_csr
        out = segment_csr(values, offsets, reduce=op)
        out = out[0] if isinstance(out, tuple) else out
    grad = torch.ones_like(out)

    def bwd():
        values.grad = None
        out.backward(grad, retain_graph=True)

    gpu_bench(bwd, group="segment_reduce_csr/gpu-backward")


@pytest.mark.torch
@pytest.mark.parametrize("case", data.CSR_CPU_CASES)
@pytest.mark.parametrize("op", data.CSR_OPS_SEL)
@pytest.mark.parametrize("impl", ["pno", "torch-composite"])
def bench_forward_cpu(benchmark, impl, op, case):
    benchmark.group = "segment_reduce_csr/cpu"
    fn = _torch_fn(impl, op, "cpu", case)
    fn()
    benchmark(fn)
