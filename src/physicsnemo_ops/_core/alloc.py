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
Output allocation, delegated to the producing framework's allocator.

Outputs come from the same provider (and memory pool) as the inputs: cupy in
-> cupy out (CuPy pool), torch in -> torch caching allocator. Other array
types are rejected. JAX arrays are immutable and allocated by XLA, so they go
through ``physicsnemo_ops.jax`` instead.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from .dtypes import DType, np_typestr


@contextmanager
def launch_on(exemplar: Any, stream: int) -> Iterator[None]:
    """
    Bind allocations inside the block to ``stream`` for the exemplar's provider.

    The memory contract assumes the launch stream is the provider's *current*
    stream, so an allocator's stream-ordered lifetime bookkeeping keeps buffers
    alive for exactly the work we enqueue. An explicit ``stream=`` that differs
    from the current stream breaks that: arrays allocated by
    :func:`allocate_like` bind to the *current* stream, but the op runs on
    ``stream``, so a temporary dropped at return could be recycled by a later
    current-stream allocation while the op is still running. Making ``stream``
    current for the allocation binds each block's lifetime to the stream the op
    uses.

    A no-op on the common path (``stream`` already current) and for providers
    without stream-ordered pools.

    Parameters
    ----------
    exemplar : Any
        An input array; its provider (cupy/torch/...) selects the stream ctx.
    stream : int
        Raw CUDA stream handle the op launches on.

    Yields
    ------
    None
    """
    provider = type(exemplar).__module__.partition(".")[0]
    if not stream:  # 0/None: default stream is already the allocation default
        yield
        return
    if provider == "cupy":
        import cupy

        with cupy.cuda.ExternalStream(stream):
            yield
    elif provider == "torch":
        import torch

        # torch.cuda.ExternalStream.__init__ is unannotated in some torch
        # versions (and torch is Any when its stubs are absent), so route the
        # call through an Any alias — a `type: ignore` would be flagged unused
        # in whichever environment does have it typed.
        cuda: Any = torch.cuda
        with cuda.stream(cuda.ExternalStream(stream)):
            yield
    else:
        yield  # allocate_like rejects other providers


def allocate_like(exemplar: Any, shape: tuple[int, ...], dtype: DType) -> Any:
    """
    Allocate an uninitialized device array with the exemplar's framework.

    Parameters
    ----------
    exemplar : Any
        An input array whose framework — and therefore allocator and memory
        pool — the output should share.
    shape : tuple[int, ...]
        Shape of the output array.
    dtype : DType
        Element dtype of the output array.

    Returns
    -------
    Any
        Uninitialized device array from the exemplar's provider: a CuPy
        ``ndarray`` (CuPy memory pool), a torch ``Tensor`` on
        ``exemplar.device`` (torch caching allocator).

    Raises
    ------
    TypeError
        If the exemplar's provider is not cupy or torch.
    """
    provider = type(exemplar).__module__.partition(".")[0]

    if provider == "cupy":
        import cupy

        return cupy.empty(shape, dtype=cupy.dtype(np_typestr(dtype)))

    if provider == "torch":
        import torch

        torch_dtype = {
            DType.FLOAT16: torch.float16,
            DType.BFLOAT16: torch.bfloat16,
            DType.FLOAT32: torch.float32,
            DType.FLOAT64: torch.float64,
            DType.INT32: torch.int32,
            DType.INT64: torch.int64,
        }[dtype]
        return torch.empty(shape, dtype=torch_dtype, device=exemplar.device)

    if provider in ("jax", "jaxlib"):
        raise TypeError("JAX arrays are not supported here: use physicsnemo_ops.jax")
    raise TypeError(
        f"don't know how to allocate outputs for {type(exemplar).__name__} "
        "(supported providers: cupy, torch)"
    )


def allocate_workspace_like(exemplar: Any, nbytes: int) -> Any:
    """
    Allocate caller-owned scratch with the exemplar's framework.

    Parameters
    ----------
    exemplar : Any
        Input array whose framework and memory pool should own the scratch.
    nbytes : int
        Minimum number of bytes required by the operation.

    Returns
    -------
    Any
        One-dimensional int32 storage with at least the requested bytes.

    Raises
    ------
    ValueError
        If nbytes is negative.

    Notes
    -----
    Int32 is used because every allocator handled by allocate_like supports
    it; callers treat the result as untyped storage.
    """
    if nbytes < 0:
        raise ValueError("workspace size must be non-negative")
    words = (nbytes + 3) // 4
    return allocate_like(exemplar, (words,), DType.INT32)
