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

"""``scatter`` sum benchmarks: ours vs each framework's native scatter-add.

The `impl` parameter puts the native baseline on the same chart.
"""

from __future__ import annotations

import _data as data
import _timing as timing
import pytest

IMPLS = ["pno", "torch-native"]


def _skip_f16_hot(dtype, ids):
    if dtype == "float16" and ids in ("zipf", "dense"):
        pytest.skip("not benchmarked")


def _torch_fn(impl, device, dtype, shape, ids):
    import torch

    arr, seg, s = data.make_problem(shape, ids, dtype)
    x = torch.from_numpy(arr).to(device)
    i = torch.from_numpy(seg).to(device)
    if impl == "pno":
        from physicsnemo_ops.torch import scatter

        return lambda: scatter(x, i, s)

    def native():
        out = torch.zeros((s, x.shape[1]), dtype=x.dtype, device=device)
        return out.index_add_(0, i, x)

    return native


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("ids", data.SEGMENT_PROFILES)
@pytest.mark.parametrize("shape", data.SEGMENT_SHAPES)
@pytest.mark.parametrize("dtype", data.SEGMENT_DTYPES)
@pytest.mark.parametrize("impl", IMPLS)
def bench_forward(gpu_bench, impl, dtype, shape, ids):
    _skip_f16_hot(dtype, ids)
    gpu_bench(_torch_fn(impl, "cuda", dtype, shape, ids), group="scatter_sum/gpu", peak_mem=True)


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("ids", data.SEGMENT_HALF_PROFILES)
@pytest.mark.parametrize("cols", data.SEGMENT_HALF_COLS, ids=lambda c: f"1e6x{c}")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def bench_forward_half(gpu_bench, dtype, cols, ids):
    """16-bit rows at several feature counts, pno only."""
    import torch
    from physicsnemo_ops.torch import scatter

    arr, seg, s = data.make_problem_cols(10**6, cols, ids)
    x = torch.from_numpy(arr).to("cuda", getattr(torch, dtype))
    i = torch.from_numpy(seg).to("cuda")
    gpu_bench(lambda: scatter(x, i, s), group="scatter_sum/gpu", peak_mem=True)


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("impl", IMPLS)
def bench_dispatch(benchmark, impl):
    """CPU-side call overhead: tiny problem, NO sync in the timed body.

    Valid only while the GPU drains the queue faster than Python fills it, so
    no backpressure accumulates across iterations or rounds.
    """
    import torch

    n, c = data.DISPATCH_SHAPE
    x = torch.randn(n, c, device="cuda")
    i = torch.randint(0, 64, (n,), device="cuda")
    if impl == "pno":
        from physicsnemo_ops.torch import scatter

        fn = lambda: scatter(x, i, 64)
    else:

        def fn():
            out = torch.zeros((64, c), device="cuda")
            return out.index_add_(0, i, x)

    timing.torch_warmup(fn)
    benchmark.group = "scatter_sum/dispatch"
    benchmark.pedantic(fn, iterations=100, rounds=10, warmup_rounds=0)
    torch.cuda.synchronize()


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("ids", ["spread", "zipf"])
@pytest.mark.parametrize("shape", data.SEGMENT_SHAPES)
@pytest.mark.parametrize("impl", IMPLS)
def bench_backward(gpu_bench, impl, shape, ids):
    import torch

    arr, seg, s = data.make_problem(shape, ids, "float32")
    x = torch.from_numpy(arr).cuda().requires_grad_()
    i = torch.from_numpy(seg).cuda()
    if impl == "pno":
        from physicsnemo_ops.torch import scatter

        y = scatter(x, i, s)
    else:
        out = torch.zeros((s, x.shape[1]), device="cuda")
        y = out.index_add(0, i, x)
    go = torch.ones_like(y)
    gpu_bench(
        lambda: torch.autograd.grad(y, x, go, retain_graph=True), group="scatter_sum/gpu-backward"
    )


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("impl", IMPLS)
def bench_compiled(gpu_bench, impl):
    """torch.compile(fullgraph=True): proves no graph breaks, measures inductor."""
    import torch

    arr, seg, s = data.make_problem("1e6x8", "spread", "float32")
    x = torch.from_numpy(arr).cuda()
    i = torch.from_numpy(seg).cuda()
    if impl == "pno":
        from physicsnemo_ops.torch import scatter

        def f(x, i):
            return scatter(x * 2 + 1, i, s)

    else:

        def f(x, i):
            out = torch.zeros((s, x.shape[1]), device="cuda")
            return out.index_add_(0, i, x * 2 + 1)

    compiled = torch.compile(f, fullgraph=True)
    gpu_bench(lambda: compiled(x, i), group="scatter_sum/gpu-compiled")


@pytest.mark.gpu
@pytest.mark.jax
@pytest.mark.parametrize("ids", data.ALT_FRONTEND_PROFILES)
@pytest.mark.parametrize("shape", data.ALT_FRONTEND_SHAPES)
@pytest.mark.parametrize("impl", ["pno", "jax-native"])
def bench_forward_jax(gpu_bench, impl, shape, ids):
    """End-to-end jitted JAX.

    No public CUDA-event API exists in JAX; the CuPy benchmark gives the
    event-level timing for the same op.
    """
    import jax.numpy as jnp

    import jax

    arr, seg, s = data.make_problem(shape, ids, "float32")
    d = jnp.asarray(arr)
    i = jnp.asarray(seg.astype("int32"))
    if impl == "pno":
        from physicsnemo_ops.jax import scatter

        f = lambda d, i: scatter(d, i, s)
    else:
        f = lambda d, i: jax.ops.segment_sum(d, i, num_segments=s)
    fn = jax.jit(f)
    gpu_bench(lambda: fn(d, i).block_until_ready(), framework="jax", group="scatter_sum/gpu-jax")


@pytest.mark.gpu
@pytest.mark.cupy
@pytest.mark.parametrize("ids", data.ALT_FRONTEND_PROFILES)
@pytest.mark.parametrize("shape", data.ALT_FRONTEND_SHAPES)
@pytest.mark.parametrize("impl", ["pno", "cupyx-native"])
def bench_forward_cupy(gpu_bench, impl, shape, ids):
    """Raw-frontend path (CuPy arrays in and out) with event-level timing."""
    import cupy
    import cupyx

    arr, seg, s = data.make_problem(shape, ids, "float32")
    d = cupy.asarray(arr)
    i = cupy.asarray(seg)
    if impl == "pno":
        from physicsnemo_ops.cuda import scatter

        fn = lambda: scatter(d, i, s)
    else:

        def fn():
            out = cupy.zeros((s, d.shape[1]), dtype=d.dtype)
            cupyx.scatter_add(out, i, d)
            return out

    gpu_bench(fn, framework="cupy", group="scatter_sum/gpu-cupy")


@pytest.mark.torch
@pytest.mark.parametrize("impl", IMPLS)
def bench_forward_cpu(benchmark, impl):
    """CPU path vs torch-native, plain wall timing."""
    benchmark.group = "scatter_sum/cpu"
    fn = _torch_fn(impl, "cpu", "float32", "1e6x8", "spread")
    fn()  # warmup: first call absorbs any lazy init
    benchmark(fn)
