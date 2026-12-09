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

"""Generic CUDA frontend for greedy farthest-point sampling."""

from __future__ import annotations

from typing import Any

from physicsnemo_ops._core import as_device_view, resolve_stream
from physicsnemo_ops.ops.farthest_point_sampling import FARTHEST_POINT_SAMPLING

from . import _via_torch


def farthest_point_sampling(
    points: Any, num_samples: int, start: Any | None = None, *, stream: int | None = None
) -> Any:
    """
    Pick ``num_samples`` points of each cloud that are far from each other.

    Greedy: the first sample is ``start`` (point 0 when ``start`` is
    ``None``), and each next sample is the point whose squared distance to
    the nearest sample so far is largest (ties go to the lowest index).

    Parameters
    ----------
    points : array-like (CUDA)
        Point cloud(s), shape ``(*batch, N, D)`` float32, finite; any object
        exposing ``__cuda_array_interface__`` or ``__dlpack__``.
    num_samples : int
        Samples per cloud, ``1 <= num_samples <= N``.
    start : array-like (CUDA) or None, optional
        Initial point index per cloud, shape ``(*batch,)`` int32 or int64,
        in ``[0, N)``. Defaults to point 0.
    stream : int, optional
        Raw cudaStream_t handle to launch on. Defaults to the producing
        framework's current stream.

    Returns
    -------
    array-like (CUDA)
        Int32 ``[*batch, num_samples]`` indices into the matching cloud, in
        the order they were picked.

    Notes
    -----
    Runs through the torch implementations, so PyTorch must be installed.
    """
    launch_stream = stream if stream is not None else resolve_stream(points)
    start_view = None if start is None else as_device_view(start, launch_stream)
    FARTHEST_POINT_SAMPLING.validate(as_device_view(points, launch_stream), num_samples, start_view)
    from physicsnemo_ops.torch import farthest_point_sampling as torch_fps

    return _via_torch.call(
        lambda p, s, k: torch_fps(p, k, s), (points, start), num_samples, stream=launch_stream
    )
