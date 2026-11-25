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
Torch frontends for ``unique_rows`` / ``lookup_rows``.

``unique_rows`` returns fixed N-row buffers with a valid prefix plus a DEVICE
``n_unique`` scalar, and never waits for the device. ``trim=True`` cuts the
outputs to the exact size, as ``torch.unique(rows, dim=0, ...)`` returns
them, at the cost of one host sync. Both are integer ops with no gradients.

Read top-down: the public functions; argument preparation; the
implementation tables (compiled ``backend`` and ``native`` torch code); then
the custom ops. ``torch/_dispatch.py`` describes how a public call reaches an
implementation.
"""

from __future__ import annotations

from jaxtyping import Int

import torch
from physicsnemo_ops import _C, _backend
from physicsnemo_ops._core.dispatch import Dispatch
from physicsnemo_ops._core.dtypes import DType
from physicsnemo_ops.ops.unique_rows import LOOKUP_ROWS, UNIQUE_ROWS

from ._dispatch import call_op
from ._spec import dtype_code, spec, torch_dtype


def unique_rows(
    rows: Int[torch.Tensor, "n_rows c"],
    index_bound: int,
    *,
    sorted: bool = True,
    return_inverse: bool = False,
    return_counts: bool = False,
    trim: bool = False,
) -> (
    Int[torch.Tensor, "n_unique c"]
    | tuple[Int[torch.Tensor, "n_unique c"], *tuple[torch.Tensor, ...]]
):
    """
    Deduplicate rows of bounded non-negative integers.

    The outputs keep N rows: ``unique[:n_unique]`` holds the distinct rows
    and the tail is zero, and ``n_unique`` is a scalar on the device, so
    nothing waits for the device. ``trim=True`` cuts the outputs to the
    exact size instead, as ``torch.unique(rows, dim=0, ...)`` returns them
    (ascending lexicographic order when ``sorted=True``), at the cost of one
    host sync on the unique count.

    Parameters
    ----------
    rows : Int[torch.Tensor, "n_rows c"]
        Integer rows, int32/int64, ``C in [1, 8]``, values in
        ``[0, index_bound)`` (checked only under
        ``PHYSICSNEMO_OPS_SYNC_DEBUG=1``).
    index_bound : int
        Exclusive upper bound on row values (e.g. the vertex count for edge
        tuples). ``index_bound**C`` must be <= 2**63.
    sorted : bool, optional
        Ascending lexicographic order — bit-exact ``torch.unique(dim=0)``
        parity and cross-call determinism (default). ``False`` leaves the
        order unspecified.
    return_inverse : bool, optional
        Also return ``inverse[n_rows]`` (int32) with
        ``unique[inverse[i]] == rows[i]``.
    return_counts : bool, optional
        Also return per-unique-row occurrence counts (int32).
    trim : bool, optional
        Cut ``unique`` and ``counts`` to the ``n_unique`` rows that are valid
        (exact-size outputs, as ``torch.unique(dim=0)`` and ``numpy.unique``
        return). That needs the count on the host, so the call waits for the
        device once. Default False: fixed ``n_rows`` outputs, no wait.

    Returns
    -------
    torch.Tensor or tuple
        ``unique``, then ``inverse`` and/or ``counts`` when requested, then
        ``n_unique`` (int32 scalar) unless ``trim``. A lone ``unique`` is
        returned as a tensor, not a tuple.

    Notes
    -----
    Integer op — no gradients. ``trim=True`` breaks a ``torch.compile``
    graph (the output size depends on the data). Advanced indexing accepts
    the int32 ``inverse`` directly; cast with ``.long()`` only where an API
    demands int64.
    """
    UNIQUE_ROWS.validate(spec(rows), index_bound)  # before the op coerces arguments
    unique, inverse, counts, n_unique = call_op(
        unique_rows_impls,
        _unique_rows_op,
        _prepare_unique,
        rows,
        index_bound,
        sorted,
        return_inverse,
        return_counts,
    )
    if trim:
        k = int(n_unique.item())
        outs = [unique[:k]]
        if return_inverse:
            outs.append(inverse)
        if return_counts:
            outs.append(counts[:k])
    else:
        outs = [unique]
        if return_inverse:
            outs.append(inverse)
        if return_counts:
            outs.append(counts)
        outs.append(n_unique.reshape(()))
    return tuple(outs) if len(outs) > 1 else outs[0]


def lookup_rows(
    reference: Int[torch.Tensor, "n_reference c"],
    queries: Int[torch.Tensor, "n_queries c"],
    index_bound: int,
    *,
    canonicalize: bool = False,
) -> Int[torch.Tensor, " n_queries"]:
    """
    Find each query row's index among the reference rows, or -1.

    The sync-free replacement for sort-based membership tests like
    physicsnemo's ``find_edges_in_reference``. ``found = indices >= 0``
    gives the membership mask.

    Parameters
    ----------
    reference : Int[torch.Tensor, "n_reference c"]
        Reference rows, int32/int64, values in ``[0, index_bound)``.
        Duplicate rows: which index wins is unspecified.
    queries : Int[torch.Tensor, "n_queries c"]
        Query rows, same dtype/width/device. Values outside
        ``[0, index_bound)`` report -1 (not an error).
    index_bound : int
        Exclusive upper bound on row values; ``index_bound**C <= 2**63``.
    canonicalize : bool, optional
        Sort each row's values ascending on both sides before matching
        (undirected-edge keys), so ``[a, b]`` matches ``[b, a]``.

    Returns
    -------
    Int[torch.Tensor, " n_queries"]
        Int32 reference row index per query; -1 = not present.

    Notes
    -----
    Integer op — no gradients. Advanced indexing accepts the int32 result
    directly; cast with ``.long()`` only where an API demands int64.
    """
    LOOKUP_ROWS.validate(spec(reference), spec(queries), index_bound)  # before the op coerces
    out: torch.Tensor = call_op(
        lookup_rows_impls,
        _lookup_rows_op,
        _prepare_lookup,
        reference,
        queries,
        index_bound,
        canonicalize,
    )
    return out


def _prepare_unique(
    rows: torch.Tensor, index_bound: int, *flags: bool
) -> tuple[torch.Tensor, int, *tuple[bool, ...]]:
    """
    Validate unique_rows arguments and make the rows contiguous.

    Parameters
    ----------
    rows : torch.Tensor
        Row tensor to validate.
    index_bound : int
        Exclusive upper bound on row values.
    *flags : bool
        ``sorted``, ``return_inverse``, ``return_counts``; passed through.

    Returns
    -------
    tuple
        The arguments in the same order, ``rows`` contiguous.

    Raises
    ------
    TypeError
        If the dtype is unsupported.
    ValueError
        If the shape, ``C`` or ``index_bound`` is out of range.
    """
    UNIQUE_ROWS.validate(spec(rows), index_bound)
    return rows.contiguous(), index_bound, *flags


def _prepare_lookup(
    reference: torch.Tensor, queries: torch.Tensor, index_bound: int, canonicalize: bool
) -> tuple[torch.Tensor, torch.Tensor, int, bool]:
    """
    Validate lookup_rows arguments and make the tensors contiguous.

    Parameters
    ----------
    reference : torch.Tensor
        Reference rows.
    queries : torch.Tensor
        Query rows.
    index_bound : int
        Exclusive upper bound on row values.
    canonicalize : bool
        Passed through.

    Returns
    -------
    tuple
        The arguments in the same order, the tensors contiguous.

    Raises
    ------
    TypeError
        If a dtype is unsupported.
    ValueError
        If shapes, devices or ``index_bound`` are inconsistent.
    """
    LOOKUP_ROWS.validate(spec(reference), spec(queries), index_bound)
    if queries.device != reference.device:
        raise ValueError("lookup_rows: reference and queries must share one device")
    return reference.contiguous(), queries.contiguous(), index_bound, canonicalize


unique_rows_impls = Dispatch("unique_rows")


lookup_rows_impls = Dispatch("lookup_rows")


@unique_rows_impls.register("backend", priority=30, supports=lambda *_: _backend.enabled())
def _backend_unique(
    rows: torch.Tensor,
    index_bound: int,
    sorted: bool,
    return_inverse: bool,
    return_counts: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Run the backend deduplication (CUDA or CPU).

    Parameters
    ----------
    rows : torch.Tensor
        Contiguous integer rows, shape ``(N, C)``, values in ``[0, index_bound)``.
    index_bound : int
        Exclusive upper bound on row values.
    sorted : bool
        Lexicographic output order (torch.unique parity) vs unspecified.
    return_inverse : bool
        Compute the inverse mapping (zeros otherwise).
    return_counts : bool
        Compute per-unique-row counts (zeros otherwise).

    Returns
    -------
    tuple of torch.Tensor
        ``(unique[N, C], inverse[N], counts[N], n_unique[1])`` — valid-prefix
        buffers; ``n_unique`` lives on ``rows``' device.
    """
    n, c = rows.shape
    device = rows.device
    unique = torch.empty((n, c), dtype=rows.dtype, device=device)
    n_unique = torch.empty(1, dtype=torch.int32, device=device)
    inverse = (
        torch.empty(n, dtype=torch.int32, device=device)
        if return_inverse
        else torch.zeros(n, dtype=torch.int32, device=device)
    )
    counts = (
        torch.empty(n, dtype=torch.int32, device=device)
        if return_counts
        else torch.zeros(n, dtype=torch.int32, device=device)
    )
    args = (
        unique.data_ptr(),
        n_unique.data_ptr(),
        rows.data_ptr(),
        n,
        c,
        index_bound,
        sorted,
        int(dtype_code(rows.dtype)),
        int(DType.INT32),
        inverse.data_ptr() if return_inverse else 0,
        counts.data_ptr() if return_counts else 0,
    )
    if not rows.is_cuda:
        _C.unique_rows_fwd_cpu(*args)
    else:
        workspace_bytes = _C.unique_rows_workspace_size(n, c, sorted)
        workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device=device)
        _C.unique_rows_fwd(
            *args,
            workspace.data_ptr() if workspace_bytes else 0,
            workspace_bytes,
            torch.cuda.current_stream(device).cuda_stream,
            device.index,
        )
    return unique, inverse, counts, n_unique


@unique_rows_impls.register("native", priority=10, inline=True)
def _native_unique(
    rows: torch.Tensor,
    index_bound: int,
    sorted: bool,
    return_inverse: bool,
    return_counts: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sort the row keys and mark the first of each run (no host sync).

    Parameters
    ----------
    rows : torch.Tensor
        Integer rows, shape ``(N, C)``, values in ``[0, index_bound)``.
    index_bound : int
        Exclusive upper bound on row values.
    sorted : bool
        Unused: the output is always in ascending order.
    return_inverse : bool
        Unused: the inverse is always computed.
    return_counts : bool
        Unused: the counts are always computed.

    Returns
    -------
    tuple of torch.Tensor
        ``(unique[N, C], inverse[N], counts[N], n_unique[1])``, the unique
        rows ascending with zero tails.
    """
    n, c = rows.shape
    keys, perm = torch.sort(_row_keys(rows, index_bound), stable=True)
    first = torch.ones_like(keys, dtype=torch.bool)
    first[1:] = keys[1:] != keys[:-1]
    slot = torch.cumsum(first, 0) - 1  # unique slot of each sorted row
    unique = rows.new_zeros((n, c)).index_copy(0, slot, rows[perm])  # equal rows: same values
    inverse = torch.empty_like(slot).index_copy(0, perm, slot).int()
    counts = torch.zeros(n, dtype=torch.int32, device=rows.device).index_add(
        0, slot, torch.ones_like(slot, dtype=torch.int32)
    )
    n_unique = first.sum().int().reshape(1)
    return unique, inverse, counts, n_unique


@lookup_rows_impls.register("backend", priority=30, supports=lambda *_: _backend.enabled())
def _backend_lookup(
    reference: torch.Tensor,
    queries: torch.Tensor,
    index_bound: int,
    canonicalize: bool,
) -> torch.Tensor:
    """
    Run the backend lookup (CUDA or CPU).

    Parameters
    ----------
    reference : torch.Tensor
        Contiguous reference rows, shape ``(R, C)``.
    queries : torch.Tensor
        Contiguous query rows, shape ``(M, C)``, same dtype as ``reference``.
    index_bound : int
        Exclusive upper bound on row values.
    canonicalize : bool
        Sort each row's values ascending on both sides before matching.

    Returns
    -------
    torch.Tensor
        Int32 ``indices[M]``: matching reference row index, or -1.
    """
    r, c = reference.shape
    m = queries.shape[0]
    indices = torch.empty(m, dtype=torch.int32, device=reference.device)
    args = (
        indices.data_ptr(),
        reference.data_ptr(),
        queries.data_ptr(),
        r,
        m,
        c,
        index_bound,
        canonicalize,
        int(dtype_code(reference.dtype)),
    )
    if not reference.is_cuda:
        _C.lookup_rows_fwd_cpu(*args)
        return indices
    workspace_bytes = _C.lookup_rows_workspace_size(r)
    workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device=reference.device)
    _C.lookup_rows_fwd(
        *args,
        workspace.data_ptr() if workspace_bytes else 0,
        workspace_bytes,
        torch.cuda.current_stream(reference.device).cuda_stream,
        reference.device.index,
    )
    return indices


@lookup_rows_impls.register("native", priority=10, inline=True)
def _native_lookup(
    reference: torch.Tensor,
    queries: torch.Tensor,
    index_bound: int,
    canonicalize: bool,
) -> torch.Tensor:
    """
    Binary-search each query's key among the sorted reference keys.

    Parameters
    ----------
    reference : torch.Tensor
        Reference rows, shape ``(R, C)``, values in ``[0, index_bound)``.
    queries : torch.Tensor
        Query rows, shape ``(M, C)``; out-of-range rows report -1.
    index_bound : int
        Exclusive upper bound on row values.
    canonicalize : bool
        Sort each row's values ascending on both sides before matching.

    Returns
    -------
    torch.Tensor
        Int32 ``indices[M]``: a matching reference row index, or -1.
    """
    if canonicalize:
        reference = reference.sort(1).values
        queries = queries.sort(1).values
    missing = torch.full((queries.shape[0],), -1, dtype=torch.int32, device=queries.device)
    if reference.shape[0] == 0:
        return missing
    keys, perm = torch.sort(_row_keys(reference, index_bound))
    in_range = ((queries >= 0) & (queries < index_bound)).all(1)
    wanted = _row_keys(queries.clamp(0, index_bound - 1), index_bound)
    at = torch.searchsorted(keys, wanted).clamp(max=keys.shape[0] - 1)
    found = in_range & (keys[at] == wanted)
    return torch.where(found, perm[at].int(), missing)


def _row_keys(rows: torch.Tensor, index_bound: int) -> torch.Tensor:
    """
    Pack each row into one mixed-radix int64 key (lexicographic order).

    Parameters
    ----------
    rows : torch.Tensor
        Integer rows, shape ``(N, C)``, values in ``[0, index_bound)``.
    index_bound : int
        The radix (``index_bound**C <= 2**63`` keeps keys in range).

    Returns
    -------
    torch.Tensor
        Int64 ``(N,)`` keys; equal rows have equal keys.
    """
    key = rows[:, 0].long()
    for j in range(1, rows.shape[1]):
        key = key * index_bound + rows[:, j].long()
    return key


@torch.library.custom_op("physicsnemo_ops::unique_rows", mutates_args=(), device_types="cuda")
def _unique_rows_op(
    rows: torch.Tensor,
    index_bound: int,
    sorted: bool,
    return_inverse: bool,
    return_counts: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Deduplicate bounded integer rows (CUDA entry point).

    Parameters
    ----------
    rows : torch.Tensor
        Integer rows, shape ``(N, C)``.
    index_bound : int
        Exclusive upper bound on row values.
    sorted : bool
        Lexicographic output order vs unspecified.
    return_inverse : bool
        Compute the inverse mapping.
    return_counts : bool
        Compute per-unique-row counts.

    Returns
    -------
    tuple of torch.Tensor
        ``(unique[N, C], inverse[N], counts[N], n_unique[1])``.
    """
    unique, inverse, counts, n_unique = unique_rows_impls(
        *_prepare_unique(rows, index_bound, sorted, return_inverse, return_counts)
    )
    return unique, inverse, counts, n_unique


@_unique_rows_op.register_kernel("cpu")
def _(rows, index_bound, sorted, return_inverse, return_counts):
    """CPU kernel for ``physicsnemo_ops::unique_rows``."""
    args = _prepare_unique(rows, index_bound, sorted, return_inverse, return_counts)
    # Host data: checking is free here (on CUDA it would cost a sync).
    if rows.numel() and bool(((rows < 0) | (rows >= index_bound)).any()):
        raise ValueError("unique_rows: row value outside [0, index_bound)")
    return unique_rows_impls(*args)


@_unique_rows_op.register_fake
def _(rows, index_bound, sorted, return_inverse, return_counts):
    """Fake-tensor shape inference rule for torch.compile."""
    outs = UNIQUE_ROWS.abstract_eval(tuple(rows.shape), dtype_code(rows.dtype), DType.INT32)
    return tuple(rows.new_empty(shape, dtype=torch_dtype(dtype)) for shape, dtype in outs)


@torch.library.custom_op("physicsnemo_ops::lookup_rows", mutates_args=(), device_types="cuda")
def _lookup_rows_op(
    reference: torch.Tensor,
    queries: torch.Tensor,
    index_bound: int,
    canonicalize: bool,
) -> torch.Tensor:
    """
    Find each query row's index in the reference rows (CUDA entry point).

    Parameters
    ----------
    reference : torch.Tensor
        Reference rows, shape ``(R, C)``.
    queries : torch.Tensor
        Query rows, shape ``(M, C)``.
    index_bound : int
        Exclusive upper bound on row values.
    canonicalize : bool
        Sort each row's values ascending on both sides before matching.

    Returns
    -------
    torch.Tensor
        Int32 ``indices[M]``: matching reference row index, or -1.
    """
    out: torch.Tensor = lookup_rows_impls(
        *_prepare_lookup(reference, queries, index_bound, canonicalize)
    )
    return out


@_lookup_rows_op.register_kernel("cpu")
def _(reference, queries, index_bound, canonicalize):
    """CPU kernel for ``physicsnemo_ops::lookup_rows``."""
    return lookup_rows_impls(*_prepare_lookup(reference, queries, index_bound, canonicalize))


@_lookup_rows_op.register_fake
def _(reference, queries, index_bound, canonicalize):
    """Fake-tensor shape inference rule for torch.compile."""
    shape, dtype = LOOKUP_ROWS.abstract_eval(tuple(queries.shape))
    return queries.new_empty(shape, dtype=torch_dtype(dtype))
