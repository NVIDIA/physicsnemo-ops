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

"""
Resolve the CUDA stream a launch must be ordered on, per producing framework.

The contract: work launches on the stream that produced (or will consume) the
tensors, so no cross-stream synchronization is ever needed. Each provider's
"current stream" is exactly that stream.

This serves the generic frontend (``physicsnemo_ops.cuda``): torch, CuPy and
other ``__cuda_array_interface__`` exporters. JAX arrays are rejected: JAX has
no user-visible current stream, and XLA hands each op its stream inside
``physicsnemo_ops.jax``.
"""

from __future__ import annotations

from typing import Any


def _provider_of(obj: Any) -> str:
    """
    Return the top-level module name of the object's type.

    Parameters
    ----------
    obj : Any
        Object whose producing framework is to be identified.

    Returns
    -------
    str
        First component of ``type(obj).__module__``, e.g. ``"torch"``.
    """
    return type(obj).__module__.partition(".")[0]


def resolve_stream(obj: Any) -> int:
    """
    Return the raw ``cudaStream_t`` handle (as int) for the object's framework.

    Parameters
    ----------
    obj : Any
        A device array produced by torch or CuPy, or any exporter
        whose ``__cuda_array_interface__`` carries a ``stream`` key.

    Returns
    -------
    int
        Raw ``cudaStream_t`` handle, per provider: torch's current stream on
        ``obj.device``, CuPy's current stream, or —
        for other CAI exporters — the interface's ``stream`` key (CAI v3),
        where ``1`` is the legacy default stream and ``2`` the per-thread
        default stream, both valid ``cudaStream_t`` handle values.

    Raises
    ------
    TypeError
        For a JAX array, or if no stream can be inferred; in the latter case
        pass ``stream=<int>`` (the raw ``cudaStream_t`` handle your work is
        ordered on) explicitly.
    """
    provider = _provider_of(obj)

    if provider in ("jax", "jaxlib"):
        raise TypeError("JAX arrays are not supported here: use physicsnemo_ops.jax")

    if provider == "torch":
        import torch

        return int(torch.cuda.current_stream(obj.device).cuda_stream)

    if provider == "cupy":
        import cupy

        return int(cupy.cuda.get_current_stream().ptr)

    cai = getattr(obj, "__cuda_array_interface__", None)
    if cai is not None and cai.get("stream") is not None:
        # CAI v3: 1 == legacy default stream, 2 == per-thread default stream;
        # both are valid cudaStream_t handle values.
        return int(cai["stream"])

    raise TypeError(
        f"cannot infer a CUDA stream for {type(obj).__name__}; pass stream=<int> "
        "explicitly (the raw cudaStream_t handle your work is ordered on)"
    )
