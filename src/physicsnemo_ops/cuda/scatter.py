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
Generic CUDA frontend for the unsorted-index ops: ``scatter``, ``gather_rows``, ``index_plan``.

Works with any array that exposes ``__cuda_array_interface__`` or DLPack
(CuPy, Numba, ...). The default floating-point sum launches the compiled
backend directly; the other reductions, the deterministic sum and the plan
helpers run through the torch frontend (zero-copy), which needs PyTorch.
"""

from __future__ import annotations

from typing import Any

from physicsnemo_ops import _C, _backend
from physicsnemo_ops._core import allocate_like, as_device_view, launch_on, resolve_stream
from physicsnemo_ops._core.determinism import are_deterministic_algorithms_enabled
from physicsnemo_ops.ops.scatter import GATHER_ROWS, INDEX_PLAN, SCATTER, IndexPlan, fold_features

from . import _via_torch


def scatter(
    values: Any,
    index: Any,
    num_rows: int,
    init: Any | None = None,
    plan: IndexPlan | None = None,
    *,
    reduce: str = "sum",
    stream: int | None = None,
) -> Any:
    """
    Reduce the rows of ``values`` that share an index (``torch_scatter.scatter``).

    ``out[r] = reduce(values[e] for e with index[e] == r)``; rows without
    entries are 0.

    Parameters
    ----------
    values : array
        Rows to reduce, of shape ``(E, ...)``. Trailing dimensions fold into
        a feature axis.
    index : array
        Output row of each row of ``values``, in ``[0, num_rows)``, in any
        order.
    num_rows : int
        Number of output rows.
    init : array or None, optional
        Start the reduction from this array: ``init + sum`` or
        ``min(init, rows)``. Rows without entries then keep ``init``. Not
        supported with ``"mean"``.
    plan : IndexPlan or None, optional
        ``index_plan(index, num_rows)``, to reuse the sort that the
        deterministic sum needs. Ignored otherwise.
    reduce : str, optional
        ``"sum"``, ``"mean"``, ``"min"`` or ``"max"``. Mean needs a floating
        dtype; min and max need f32/f64/i32/i64.
    stream : int or None, optional
        Raw ``cudaStream_t`` to run on; defaults to the current stream.

    Returns
    -------
    array
        The reduced rows, of shape ``(num_rows, *values.shape[1:])``, in the
        framework of ``values``.

    Notes
    -----
    Floating-point ``"sum"`` / ``"mean"`` are not bitwise reproducible run to
    run by default. Under ``physicsnemo_ops.use_deterministic_algorithms(True)``
    they sum in a fixed order, which is slower.
    """
    launch_stream = stream if stream is not None else resolve_stream(values)
    v = as_device_view(values, launch_stream)
    ids = as_device_view(index, launch_stream)
    i = as_device_view(init, launch_stream) if init is not None else None
    plan_views = (
        (None, None)
        if plan is None
        else (as_device_view(plan.perm, launch_stream), as_device_view(plan.offsets, launch_stream))
    )
    SCATTER.validate(v, ids, num_rows, i, *plan_views, reduce)
    if reduce != "sum" or are_deterministic_algorithms_enabled() or not _backend.enabled():
        return _via_torch.call_op(
            "scatter", values, index, num_rows, init, plan, reduce=reduce, stream=launch_stream
        )
    out_shape, out_dtype = SCATTER.abstract_eval(v.shape, v.dtype, num_rows)
    n, c = fold_features(v.shape)
    # Allocate the output on the launch stream so its pool lifetime binds to the
    # stream the work runs on (matters when stream= differs from current).
    with launch_on(values, launch_stream):
        out = allocate_like(values, out_shape, out_dtype)
        _C.segment_sum_fwd(
            as_device_view(out, launch_stream).ptr,
            v.ptr,
            ids.ptr,
            n,
            c,
            num_rows,
            int(v.dtype),
            int(ids.dtype),
            launch_stream,
            i.ptr if i is not None else 0,
            v.device_id,  # launch on the GPU `values` lives on (-1 = current)
        )
    return out


def gather_rows(
    values: Any, index: Any, plan: IndexPlan | None = None, *, stream: int | None = None
) -> Any:
    """
    Gather rows: ``out[e] = values[index[e]]``.

    Parameters
    ----------
    values : array
        Rows to gather from, of shape ``(M, ...)``.
    index : array
        Row of ``values`` each output row copies, in ``[0, M)``.
    plan : IndexPlan or None, optional
        Accepted for parity with the other frontends, where it serves the
        deterministic gradient; this frontend has no gradients.
    stream : int or None, optional
        Raw ``cudaStream_t`` to run on; defaults to the current stream.

    Returns
    -------
    array
        The gathered rows, of shape ``(E, *values.shape[1:])``.
    """
    launch_stream = stream if stream is not None else resolve_stream(values)
    arrays = (values, index) if plan is None else (values, index, plan.perm, plan.offsets)
    GATHER_ROWS.validate(*(as_device_view(a, launch_stream) for a in arrays))
    return _via_torch.call_op("gather_rows", values, index, plan, stream=launch_stream)


def index_plan(index: Any, num_rows: int, *, stream: int | None = None) -> IndexPlan:
    """
    Sort an index once, for reuse by ``scatter`` and ``gather_rows``.

    Parameters
    ----------
    index : array
        1-D int32/int64 index.
    num_rows : int
        Number of rows the index addresses.
    stream : int or None, optional
        Raw ``cudaStream_t`` to run on; defaults to the current stream.

    Returns
    -------
    IndexPlan
        ``perm`` (positions of ``index`` in ascending index order, stable)
        and ``offsets`` (the CSR pointer over ``index[perm]``).
    """
    launch_stream = stream if stream is not None else resolve_stream(index)
    INDEX_PLAN.validate(as_device_view(index, launch_stream), num_rows)
    return IndexPlan(*_via_torch.call_op("index_plan", index, num_rows, stream=launch_stream))
