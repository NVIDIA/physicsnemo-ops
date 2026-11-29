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

"""GPU timing helpers for the pytest-benchmark suite.

The timing contract: real warmup of the exact timed callable before any
measurement, all timing on the framework's current stream, never
empty_cache() between iterations, and pedantic mode only (auto-calibration
times an unsynced queue, not the op).
"""

from __future__ import annotations

import numpy as np
from _data import FULL, SMOKE

WARMUP_ITERS = 2 if SMOKE else 10
EVENT_ITERS = 10 if SMOKE else 50
EVENT_BUDGET_S = 0.25  # cap on total kernel-median sampling time per entry
ROUNDS = 5 if SMOKE else (30 if FULL else 15)
# Cap on total pedantic measurement time per entry: slow calls get fewer
# rounds (floor 5) instead of multiplying a multi-second call by 30.
ROUND_BUDGET_S = 1.0 if SMOKE else (10.0 if FULL else 4.0)


def torch_warmup(fn):
    import torch

    for _ in range(WARMUP_ITERS):
        fn()
    torch.cuda.synchronize()


def torch_sync():
    import torch

    torch.cuda.synchronize()


def median_event_seconds_torch(fn, iters: int = EVENT_ITERS) -> float:
    """Median CUDA-event time of fn() on torch's current stream, in seconds.

    Caller must have warmed up already.
    """
    import torch

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    stops = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):  # events record on the current stream
        starts[i].record()
        fn()
        stops[i].record()
    stops[-1].synchronize()  # one sync at the end, not per iteration
    return float(np.median([s.elapsed_time(e) for s, e in zip(starts, stops, strict=True)])) * 1e-3


def cupy_warmup(fn):
    import cupy

    for _ in range(WARMUP_ITERS):
        fn()
    cupy.cuda.get_current_stream().synchronize()


def cupy_sync():
    import cupy

    cupy.cuda.get_current_stream().synchronize()


def median_event_seconds_cupy(fn, iters: int = EVENT_ITERS) -> float:
    """Median CUDA-event time of fn() on cupy's current stream, in seconds."""
    import cupy

    stream = cupy.cuda.get_current_stream()
    starts = [cupy.cuda.Event() for _ in range(iters)]
    stops = [cupy.cuda.Event() for _ in range(iters)]
    for i in range(iters):
        starts[i].record(stream)
        fn()
        stops[i].record(stream)
    stops[-1].synchronize()
    return (
        float(
            np.median(
                [cupy.cuda.get_elapsed_time(s, e) for s, e in zip(starts, stops, strict=True)]
            )
        )
        * 1e-3
    )
