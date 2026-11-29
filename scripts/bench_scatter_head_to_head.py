#!/usr/bin/env python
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

"""Head-to-head: torch scatter_add patterns vs physicsnemo_ops scatter.

Compares, on identical data:
  scatter_add  - torch.Tensor.scatter_add_ with the expanded 1-D index
                 (a common pattern in mesh code)
  index_add    - torch.Tensor.index_add_ (the cleaner native equivalent)
  scatter      - physicsnemo_ops.torch.scatter

Shapes are mesh-representative: (N,) scalars and (N, 3) vectors scattered
from flattened cell corners to points (num_segments ~ N/6, unsorted ids).

Timing discipline matches benchmarks/python/_timing.py: warmup to allocator
steady state, then median CUDA-event time on the current stream. Run:

    uv run python scripts/bench_scatter_head_to_head.py [--backward]
"""

from __future__ import annotations

import argparse

import numpy as np

import torch
from physicsnemo_ops.torch import scatter

WARMUP = 10
ITERS = 50

# (label, N rows, feature shape). N/6 ~ tri-mesh cells->points ratio.
CASES = [
    ("100k x ()", 100_000, ()),
    ("100k x 3", 100_000, (3,)),
    ("1M x ()", 1_000_000, ()),
    ("1M x 3", 1_000_000, (3,)),
    ("10M x ()", 10_000_000, ()),
    ("10M x 3", 10_000_000, (3,)),
    ("30M x 3", 30_000_000, (3,)),
]


def median_event_ms(fn) -> float:
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(ITERS)]
    stops = [torch.cuda.Event(enable_timing=True) for _ in range(ITERS)]
    for i in range(ITERS):
        starts[i].record()
        fn()
        stops[i].record()
    stops[-1].synchronize()
    return float(np.median([s.elapsed_time(e) for s, e in zip(starts, stops, strict=True)]))


def make_impls(data, ids, num_segments, backward):
    feat = data.shape[1:]
    expanded = ids.view(-1, *([1] * len(feat))).expand_as(data)  # built once, not per call

    def scatter_add():
        out = torch.zeros((num_segments, *feat), dtype=data.dtype, device=data.device)
        return out.scatter_add_(0, expanded, data)

    def index_add():
        out = torch.zeros((num_segments, *feat), dtype=data.dtype, device=data.device)
        return out.index_add_(0, ids, data)

    def seg_sum():
        return scatter(data, ids, num_segments)

    impls = {"scatter_add": scatter_add, "index_add": index_add, "scatter": seg_sum}
    if not backward:
        return impls

    def with_grad(fwd):
        def run():
            x = data.detach().requires_grad_()
            # rebuild the graph each iteration so backward is fully timed

            if fwd is seg_sum:
                y = scatter(x, ids, num_segments)
            elif fwd is index_add:
                y = torch.zeros((num_segments, *feat), dtype=x.dtype, device=x.device)
                y = y.index_add(0, ids, x)
            else:
                y = torch.zeros((num_segments, *feat), dtype=x.dtype, device=x.device)
                y = y.scatter_add(0, expanded, x)
            y.backward(torch.ones_like(y))

        return run

    return {name: with_grad(fn) for name, fn in impls.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backward", action="store_true", help="time forward+backward")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "needs a CUDA device"
    print(f"GPU: {torch.cuda.get_device_name()}  torch {torch.__version__}")
    print(
        f"mode: {'forward+backward' if args.backward else 'forward'}, "
        f"median of {ITERS} CUDA-event samples, f32, ids ~ U[0, N/6)\n"
    )

    header = f"{'case':>10} | {'scatter_add':>12} | {'index_add':>12} | {'scatter':>12} | speedup"
    print(header)
    print("-" * len(header))

    rng = np.random.default_rng(0)
    for label, n, feat in CASES:
        num_segments = max(n // 6, 1)
        data = torch.from_numpy(rng.standard_normal((n, *feat)).astype(np.float32)).cuda()
        ids = torch.from_numpy(rng.integers(0, num_segments, n)).cuda()

        impls = make_impls(data, ids, num_segments, args.backward)
        # correctness cross-check before timing
        ref = torch.zeros((num_segments, *feat), device="cuda").index_add_(0, ids, data)
        torch.testing.assert_close(scatter(data, ids, num_segments), ref, rtol=1e-4, atol=1e-4)

        times = {name: median_event_ms(fn) for name, fn in impls.items()}
        speedup = times["scatter_add"] / times["scatter"]
        print(
            f"{label:>10} | {times['scatter_add']:>10.3f}ms | {times['index_add']:>10.3f}ms | "
            f"{times['scatter']:>10.3f}ms | {speedup:>5.2f}x vs scatter_add"
        )
        del data, ids, impls


if __name__ == "__main__":
    main()
