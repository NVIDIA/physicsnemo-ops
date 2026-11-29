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
Generic CUDA frontend for ``unique_rows`` / ``lookup_rows``.

Accepts any object exposing ``__cuda_array_interface__`` or ``__dlpack__``
(CuPy, ...). Valid-prefix outputs with a device ``n_unique`` — the
sync-free form; ``trim=True`` cuts them to size at the cost of one host sync.
"""

from __future__ import annotations

from typing import Any

from physicsnemo_ops import _C, _backend
from physicsnemo_ops._core import (
    allocate_like,
    allocate_workspace_like,
    as_device_view,
    launch_on,
    resolve_stream,
)
from physicsnemo_ops._core.dtypes import DType
from physicsnemo_ops.ops.unique_rows import LOOKUP_ROWS, UNIQUE_ROWS

from . import _via_torch


def unique_rows(
    rows: Any,
    index_bound: int,
    *,
    sorted: bool = True,
    return_inverse: bool = False,
    return_counts: bool = False,
    trim: bool = False,
    stream: int | None = None,
) -> Any:
    """
    Deduplicate rows of bounded non-negative integers.

    Valid-prefix outputs: ``unique[:n_unique]`` holds the distinct rows
    (zero tails) and ``n_unique`` is a DEVICE int32 scalar — nothing here
    synchronizes the host.

    Parameters
    ----------
    rows : array-like (CUDA)
        Integer rows, shape ``(N, C)``, int32/int64, ``C in [1, 8]``,
        values in ``[0, index_bound)``.
    index_bound : int
        Exclusive upper bound on row values; ``index_bound**C <= 2**63``.
    sorted : bool, optional
        Ascending lexicographic order (deterministic, default) vs
        unspecified order.
    return_inverse : bool, optional
        Also return ``inverse[N]`` (int32) with
        ``unique[inverse[i]] == rows[i]``.
    return_counts : bool, optional
        Also return per-unique-row occurrence counts (int32, valid prefix).
    trim : bool, optional
        Cut ``unique`` and ``counts`` to the ``n_unique`` rows that are valid
        (exact-size outputs, as ``torch.unique(dim=0)`` and ``numpy.unique``
        return). That needs the count on the host, so the call waits for the
        device once. Default False: fixed ``n_rows`` outputs, no wait.
    stream : int, optional
        Raw cudaStream_t handle to launch on. Defaults to the producing
        framework's current stream.

    Returns
    -------
    array or tuple of arrays
        ``unique``, then ``inverse`` and/or ``counts`` when requested, then
        ``n_unique`` (int32 scalar) unless ``trim``; allocated with the same
        framework as ``rows``. A lone ``unique`` is returned as an array, not
        a tuple.
    """
    launch_stream = stream if stream is not None else resolve_stream(rows)
    view = as_device_view(rows, launch_stream)
    UNIQUE_ROWS.validate(view, index_bound)
    if not _backend.enabled():
        return _via_torch.call_op(
            "unique_rows",
            rows,
            index_bound,
            sorted=sorted,
            return_inverse=return_inverse,
            return_counts=return_counts,
            trim=trim,
            stream=launch_stream,
        )

    n, c = view.shape
    workspace_bytes = _C.unique_rows_workspace_size(n, c, sorted)
    with launch_on(rows, launch_stream):
        unique = allocate_like(rows, (n, c), view.dtype)
        inverse = allocate_like(rows, (n,), DType.INT32) if return_inverse else None
        counts = allocate_like(rows, (n,), DType.INT32) if return_counts else None
        n_unique = allocate_like(rows, (1,), DType.INT32)
        workspace = allocate_workspace_like(rows, workspace_bytes)

        _C.unique_rows_fwd(
            as_device_view(unique, launch_stream).ptr,
            as_device_view(n_unique, launch_stream).ptr,
            view.ptr,
            n,
            c,
            index_bound,
            sorted,
            int(view.dtype),
            int(DType.INT32),
            as_device_view(inverse, launch_stream).ptr if inverse is not None else 0,
            as_device_view(counts, launch_stream).ptr if counts is not None else 0,
            as_device_view(workspace, launch_stream).ptr if workspace_bytes else 0,
            workspace_bytes,
            launch_stream,
            view.device_id,  # launch on the GPU `rows` lives on (-1 = current)
        )
        n_unique = n_unique.reshape(())
        # Read on the launch stream, inside this block: outside it the copy
        # would run on the caller's current stream, before the kernel.
        k = int(n_unique) if trim else 0
    if trim:
        unique = unique[:k]
        counts = counts[:k] if counts is not None else None
    outs = [unique]
    if return_inverse:
        outs.append(inverse)
    if return_counts:
        outs.append(counts)
    if not trim:
        outs.append(n_unique)
    return tuple(outs) if len(outs) > 1 else outs[0]


def lookup_rows(
    reference: Any,
    queries: Any,
    index_bound: int,
    *,
    canonicalize: bool = False,
    stream: int | None = None,
) -> Any:
    """
    Find each query row's index among the reference rows, or -1.

    Parameters
    ----------
    reference : array-like (CUDA)
        Reference rows, shape ``(R, C)``, int32/int64, values in
        ``[0, index_bound)``. Duplicate rows: unspecified pick.
    queries : array-like (CUDA)
        Query rows, same dtype/width. Out-of-range values report -1.
    index_bound : int
        Exclusive upper bound on row values; ``index_bound**C <= 2**63``.
    canonicalize : bool, optional
        Sort each row's values ascending on both sides before matching
        (undirected-edge keys).
    stream : int, optional
        Raw cudaStream_t handle to launch on.

    Returns
    -------
    array-like (CUDA)
        Int32 ``indices[M]``: matching reference row index, or -1.
    """
    launch_stream = stream if stream is not None else resolve_stream(reference)
    ref_view = as_device_view(reference, launch_stream)
    qry_view = as_device_view(queries, launch_stream)
    LOOKUP_ROWS.validate(ref_view, qry_view, index_bound)
    if not _backend.enabled():
        return _via_torch.call_op(
            "lookup_rows",
            reference,
            queries,
            index_bound,
            canonicalize=canonicalize,
            stream=launch_stream,
        )

    r, c = ref_view.shape
    m = qry_view.shape[0]
    workspace_bytes = _C.lookup_rows_workspace_size(r)
    with launch_on(reference, launch_stream):
        indices = allocate_like(reference, (m,), DType.INT32)
        workspace = allocate_workspace_like(reference, workspace_bytes)

        _C.lookup_rows_fwd(
            as_device_view(indices, launch_stream).ptr,
            ref_view.ptr,
            qry_view.ptr,
            r,
            m,
            c,
            index_bound,
            canonicalize,
            int(ref_view.dtype),
            as_device_view(workspace, launch_stream).ptr if workspace_bytes else 0,
            workspace_bytes,
            launch_stream,
            ref_view.device_id,  # launch on the GPU `reference` lives on
        )
    return indices
