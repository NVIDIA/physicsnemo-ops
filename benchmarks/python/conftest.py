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

"""Benchmark-suite fixtures: capability skips + the sanctioned GPU timing path.

Run with:  pytest benchmarks/python --benchmark-only -m gpu        (GPU stream)
           pytest benchmarks/python --benchmark-only -m "not gpu"  (CPU stream)

``gpu_bench`` is the ONLY sanctioned way to benchmark a GPU callable here:
pytest-benchmark's auto-calibration would launch an unsynced callable
thousands of times and measure queue-fill, not the op. The fixture warms up
per the timing contract (see ``_timing.py``), tracks synced end-to-end wall
via pedantic mode, and stashes CUDA-event kernel medians in extra_info.
"""

from __future__ import annotations

import importlib.util
import os
import sys

import pytest

# JAX's default XLA client grabs 75% of device memory up front — fatal in a
# process where torch/cupy pools also live. Must be set before jax imports.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


# Capability block follows tests/conftest.py (kept in sync by hand). The `pno`
# cases run whichever implementation the dispatch table picks (set PNO_IMPL to
# choose); the `pno` cases of modules not listed in `_NATIVE_OPS` skip when the
# backend is not in use.
HAS_TORCH = _has_module("torch")
HAS_JAX = _has_module("jax")
HAS_CUPY = _has_module("cupy")


from physicsnemo_ops import _backend

HAS_BACKEND = _backend.enabled()


def _gpu_available() -> bool:
    if HAS_TORCH:
        import torch

        return torch.cuda.is_available()
    if HAS_CUPY:
        import cupy

        try:
            return cupy.cuda.runtime.getDeviceCount() > 0
        except cupy.cuda.runtime.CUDARuntimeError:
            return False
    return False


HAS_GPU = _gpu_available()

if os.environ.get("PNO_REQUIRE_GPU") == "1" and not HAS_GPU:
    raise pytest.UsageError(
        "PNO_REQUIRE_GPU=1 but no CUDA device is visible — refusing to silently skip the GPU suite"
    )

_SKIPS = {
    "gpu": (HAS_GPU, "no CUDA device"),
    "torch": (HAS_TORCH, "torch not installed"),
    "jax": (HAS_JAX, "jax not installed"),
    "cupy": (HAS_CUPY, "cupy not installed"),
}


# `peer_smoke`: one small case per op family that has a framework peer.
# `-m peer_smoke` runs it with every impl (pno next to its peers); without
# the backend only the peers run. (module, function) -> the params
# (other than `impl`) that pick the case.
PEER_SMOKE = {
    ("bench_scatter", "bench_forward"): {
        "dtype": "float32",
        "shape": "1e6x8",
        "ids": "spread",
    },
    ("bench_scatter", "bench_forward_cpu"): {},
    ("bench_scatter_minmax", "bench_forward"): {"op": "max", "shape": "1e6x8", "ids": "spread"},
    ("bench_scatter_minmax", "bench_forward_cpu"): {"op": "max"},
    ("bench_knn", "bench_forward"): {"k": "8", "case": "uniform"},
    ("bench_knn", "bench_forward_cpu"): {"case": "uniform"},
    ("bench_radius_search", "bench_forward"): {"case": "small-p4096-q2048-r0p05-k32"},
    ("bench_radius_search", "bench_forward_cpu"): {},
    ("bench_sdf", "bench_query"): {
        "mesh": "car-82k",
        "queries": "scatter8k",
        "sign": "pseudo_normal",
    },
    ("bench_unique_rows", "bench_unique"): {"case": "1e5x2-small"},
    ("bench_unique_rows", "bench_unique_cpu"): {},
    ("bench_attention", "bench_forward"): {"kind": "sdpa", "dtype": "float32"},
    ("bench_fused_mlp", "bench_forward"): {"shape": "c64-l3", "dtype": "float32"},
}


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "peer_smoke: one small pno-vs-peer case per op family (PEER_SMOKE)"
    )


def _is_peer_smoke(item: pytest.Item) -> bool:
    want = PEER_SMOKE.get((item.module.__name__, getattr(item, "originalname", item.name)))
    if want is None:
        return False
    params = item.callspec.params if hasattr(item, "callspec") else {}
    return all(str(params.get(k)) == v for k, v in want.items())


# Benchmark modules whose `pno` cases also run without the backend.
_NATIVE_OPS = ("farthest_point_sampling", "knn", "radius_search", "scatter")


def _needs_backend(item: pytest.Item) -> bool:
    # Framework peers are the `impl` values not starting with "pno"; pno cases
    # need the backend unless their module is in `_NATIVE_OPS`.
    params = item.callspec.params if hasattr(item, "callspec") else {}
    if "impl" in params and not str(params["impl"]).startswith("pno"):
        return False
    if "cupy" in item.name:  # CuPy-frontend cases are measured with the backend only
        return True
    return not any(f"bench_{op}" in item.module.__name__ for op in _NATIVE_OPS)


@pytest.hookimpl(tryfirst=True)  # before -m deselects on peer_smoke
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        if _is_peer_smoke(item):
            item.add_marker(pytest.mark.peer_smoke)
        if not HAS_BACKEND and _needs_backend(item):
            item.add_marker(pytest.mark.skip(reason="needs the backend (not in use)"))
        for marker, (available, reason) in _SKIPS.items():
            if marker in item.keywords and not available:
                item.add_marker(pytest.mark.skip(reason=reason))


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Release the OTHER frameworks' memory pools before each GPU benchmark.

    torch/jax/cupy caching allocators each hoard freed device memory; in one
    process the first framework's pool starves the next. Never touches pools
    between timed iterations — only at test boundaries, and only pools already
    imported.
    """
    if "gpu" not in item.keywords or not HAS_GPU:
        return
    if "torch" not in item.keywords and "torch" in sys.modules:
        import torch

        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    if "cupy" not in item.keywords and "cupy" in sys.modules:
        import cupy

        cupy.cuda.get_current_stream().synchronize()
        cupy.get_default_memory_pool().free_all_blocks()


@pytest.fixture
def gpu_bench(benchmark):
    """Benchmark a GPU callable per the timing contract; see module docstring."""
    import _timing as timing

    def run(
        fn,
        *,
        framework: str = "torch",
        group: str | None = None,
        rounds: int | None = None,
        kernel_median: bool = True,
        peak_mem: bool = False,
    ):
        if group is not None:
            benchmark.group = group

        if framework == "torch":
            warmup, sync, median = (
                timing.torch_warmup,
                timing.torch_sync,
                timing.median_event_seconds_torch,
            )
        elif framework == "cupy":
            warmup, sync, median = (
                timing.cupy_warmup,
                timing.cupy_sync,
                timing.median_event_seconds_cupy,
            )
        else:  # jax: fn must block internally; no public CUDA-event API exists
            for _ in range(timing.WARMUP_ITERS):
                fn()
            warmup = sync = median = None

        if sync is not None:
            warmup(fn)  # absorbs first-call costs + allocator growth; never empty_cache

            def synced():
                fn()
                sync()

        else:
            synced = fn

        # Probe one synced call to budget the rounds (ROUND_BUDGET_S cap).
        import time as _time

        t0 = _time.perf_counter()
        synced()
        probe = _time.perf_counter() - t0
        max_rounds = rounds or timing.ROUNDS
        budgeted = max(5, min(max_rounds, int(timing.ROUND_BUDGET_S / max(probe, 1e-9))))

        benchmark.pedantic(synced, rounds=budgeted, iterations=1, warmup_rounds=0)

        if kernel_median and median is not None:
            # Budget the event loop: many iterations of a slow call waste
            # wall clock — the median stabilizes far earlier.
            try:
                per_call = float(benchmark.stats.stats.median)
            except AttributeError:
                per_call = 0.0
            iters = timing.EVENT_ITERS
            if per_call > 0:
                iters = max(5, min(iters, int(timing.EVENT_BUDGET_S / per_call)))
            benchmark.extra_info["kernel_median_s"] = median(fn, iters)
        if peak_mem and framework == "torch":
            import torch

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            fn()
            torch.cuda.synchronize()
            benchmark.extra_info["gpu_peak_bytes"] = float(torch.cuda.max_memory_allocated())

    return run
