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
Generic CUDA frontend for the CSR segment ops: ``segment_csr`` and ``gather_csr``.

Works with any array that exposes ``__cuda_array_interface__`` or DLPack
(CuPy, Numba, ...). ``segment_csr`` launches the compiled backend directly;
without it, and for ``gather_csr``, the call runs through the torch frontend
(zero-copy), which needs PyTorch.
"""

from __future__ import annotations

from typing import Any

from physicsnemo_ops import _C, _backend
from physicsnemo_ops._core import allocate_like, as_device_view, launch_on, resolve_stream
from physicsnemo_ops.ops.scatter import fold_features
from physicsnemo_ops.ops.segment_csr import CSR_OP_CODES, GATHER_CSR, SEGMENT_CSR

from . import _via_torch


def segment_csr(
    values: Any,
    offsets: Any,
    *,
    reduce: str = "sum",
    ddof: int = 0,
    return_indices: bool = False,
    stream: int | None = None,
) -> Any:
    """
    Reduce contiguous row ranges of ``values`` (``torch_scatter.segment_csr``).

    ``out[s] = reduce(values[offsets[s]:offsets[s + 1]])``; empty segments
    are 0. Deterministic for every reduction.

    Parameters
    ----------
    values : array
        Rows to reduce, sorted by segment, of shape ``(E, ...)``. Trailing
        dimensions fold into a feature axis.
    offsets : array
        Monotone CSR pointer of length ``S + 1``: segment ``s`` owns rows
        ``offsets[s]:offsets[s + 1]``.
    reduce : str, optional
        ``"sum"``, ``"mean"``, ``"var"``, ``"min"`` or ``"max"``. Mean and
        var need a floating dtype; min and max need f32/f64/i32/i64.
    ddof : int, optional
        Delta degrees of freedom of ``"var"``: 0 (population, default) or 1.
        Segments with ``n - ddof <= 0`` give 0.
    return_indices : bool, optional
        With ``"min"`` / ``"max"``, also return the int32 row index of each
        extremum (lowest index on ties, -1 for empty segments).
    stream : int or None, optional
        Raw ``cudaStream_t`` to run on; defaults to the current stream.

    Returns
    -------
    array or tuple
        The reduced rows, of shape ``(S, *values.shape[1:])``, in the
        framework of ``values``; with ``return_indices``, ``(out, indices)``.
    """
    launch_stream = stream if stream is not None else resolve_stream(values)
    v = as_device_view(values, launch_stream)
    o = as_device_view(offsets, launch_stream)
    SEGMENT_CSR.validate(v, o, reduce, ddof, return_indices)
    if not _backend.enabled():
        return _via_torch.call_op(
            "segment_csr",
            values,
            offsets,
            reduce=reduce,
            ddof=ddof,
            return_indices=return_indices,
            stream=launch_stream,
        )
    num_segments = o.shape[0] - 1
    out_shape, out_dtype = SEGMENT_CSR.abstract_eval(v.shape, v.dtype, num_segments)
    e, c = fold_features(v.shape)
    with launch_on(values, launch_stream):
        out = allocate_like(values, out_shape, out_dtype)
        arg = None
        if return_indices:
            _, (arg_shape, arg_dtype) = SEGMENT_CSR.abstract_eval(
                v.shape, v.dtype, num_segments, True
            )
            arg = allocate_like(values, arg_shape, arg_dtype)
        _C.segment_reduce_csr_fwd(
            as_device_view(out, launch_stream).ptr,
            v.ptr,
            o.ptr,
            e,
            c,
            num_segments,
            int(v.dtype),
            int(o.dtype),
            CSR_OP_CODES[reduce],
            ddof,
            launch_stream,
            as_device_view(arg, launch_stream).ptr if arg is not None else 0,
            v.device_id,  # launch on the GPU `values` lives on (-1 = current)
        )
    return (out, arg) if return_indices else out


def gather_csr(
    values: Any, offsets: Any, num_rows: int | None = None, *, stream: int | None = None
) -> Any:
    """
    Repeat each segment's row over its range (``torch_scatter.gather_csr``).

    ``out[offsets[s]:offsets[s + 1]] = values[s]``: the transpose of
    ``segment_csr(reduce="sum")``.

    Parameters
    ----------
    values : array
        One row per segment, of shape ``(S, ...)``; any dtype.
    offsets : array
        Monotone CSR pointer of length ``S + 1``.
    num_rows : int or None, optional
        Number of output rows, ``offsets[-1]``. Read from ``offsets`` (one
        host sync) when not given.
    stream : int or None, optional
        Raw ``cudaStream_t`` to run on; defaults to the current stream.

    Returns
    -------
    array
        The repeated rows, of shape ``(num_rows, *values.shape[1:])``.
    """
    launch_stream = stream if stream is not None else resolve_stream(values)
    GATHER_CSR.validate(
        as_device_view(values, launch_stream), as_device_view(offsets, launch_stream), num_rows
    )
    return _via_torch.call_op("gather_csr", values, offsets, num_rows, stream=launch_stream)
