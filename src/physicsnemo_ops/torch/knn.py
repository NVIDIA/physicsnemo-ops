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

"""PyTorch frontend for exact 3D k-nearest-neighbor search (forward-only)."""

from __future__ import annotations

import math

from jaxtyping import Float, Int

import torch
from physicsnemo_ops import _C, _backend
from physicsnemo_ops._core.dispatch import Dispatch
from physicsnemo_ops.ops.knn import KNN, backend_max_k

from . import _triton
from ._dispatch import _dispatch_mode_depth, _functorch_active, _jit_is_tracing, traced_call
from ._spec import spec, torch_dtype

# Distance-matrix elements per chunk (64 MB of float32; peak use is a few
# times that).
_CHUNK_ELEMENTS = 1 << 24


def _validate(points: torch.Tensor, queries: torch.Tensor, k: int) -> None:
    """
    Validate kNN arguments against the op definition.

    Parameters
    ----------
    points : torch.Tensor
        Reference points.
    queries : torch.Tensor
        Query points.
    k : int
        Neighbor count.

    Raises
    ------
    TypeError
        If the definition rejects a type.
    ValueError
        If the definition rejects a shape, device, or value.
    """
    KNN.validate(spec(points), spec(queries), k)


def _flatten_batch(
    points: torch.Tensor, queries: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """
    Fold leading batch dims into one and make both clouds contiguous.

    Parameters
    ----------
    points : torch.Tensor
        Reference points, shape ``(*batch, N, 3)``.
    queries : torch.Tensor
        Query points, shape ``(*batch, Q, 3)``.

    Returns
    -------
    points : torch.Tensor
        Contiguous ``(B, N, 3)``.
    queries : torch.Tensor
        Contiguous ``(B, Q, 3)``.
    batch_shape : tuple of int
        The original leading dims (empty for unbatched inputs).
    """
    batch_shape = tuple(points.shape[:-2])
    # Explicit batch size: reshape(-1, 0, D) is ambiguous for N == 0.
    batch = math.prod(batch_shape)
    dim = points.shape[-1]
    pts = points.reshape(batch, points.shape[-2], dim).contiguous()
    qry = queries.reshape(batch, queries.shape[-2], dim).contiguous()
    return pts, qry, batch_shape


def _pad_to_3d(points: torch.Tensor, queries: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Zero-pad 1D or 2D point clouds to 3D for the 3D backend and Triton kernels.

    Parameters
    ----------
    points : torch.Tensor
        Contiguous ``(B, N, D)`` float32 with ``1 <= D <= 3``.
    queries : torch.Tensor
        Contiguous ``(B, Q, D)`` float32 with ``1 <= D <= 3``.

    Returns
    -------
    points : torch.Tensor
        Contiguous ``(B, N, 3)`` float32.
    queries : torch.Tensor
        Contiguous ``(B, Q, 3)`` float32.
    """
    dim = points.shape[-1]
    if dim == 3:
        return points, queries
    pad = (0, 3 - dim)
    return (
        torch.nn.functional.pad(points, pad).contiguous(),
        torch.nn.functional.pad(queries, pad).contiguous(),
    )


def _squared_distances(queries: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """
    Compute squared distances between every query and every point of its cloud.

    Parameters
    ----------
    queries : torch.Tensor
        ``(B, q, 3)`` float32.
    points : torch.Tensor
        ``(B, n, 3)`` float32.

    Returns
    -------
    torch.Tensor
        ``(B, q, n)`` float32, summed as ``dx*dx + dy*dy + dz*dz``; ``+inf``
        where either coordinate set is not finite.
    """
    if points.shape[-1] == 3:
        dx = points[:, None, :, 0] - queries[:, :, None, 0]
        dy = points[:, None, :, 1] - queries[:, :, None, 1]
        dz = points[:, None, :, 2] - queries[:, :, None, 2]
        d2 = dx * dx + dy * dy + dz * dz
    else:
        d2 = torch.cdist(
            queries, points, p=2.0, compute_mode="donot_use_mm_for_euclid_dist"
        ).square()
    # NaN / inf never match: give them a distance nothing finite exceeds.
    return torch.where(torch.isfinite(d2), d2, torch.inf)


def _k_smallest(d2: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Select the k smallest entries of each row, ordered by (distance, index).

    ``topk`` alone does not say which of several equal distances it keeps,
    so it runs on one int64 key per entry: the float's bits (which order
    like the value for non-negative floats) above the column index.

    Parameters
    ----------
    d2 : torch.Tensor
        ``(..., n)`` non-negative float32, with ``n >= k``.
    k : int
        Entries to keep.

    Returns
    -------
    indices : torch.Tensor
        ``(..., k)`` int64 column indices.
    dists : torch.Tensor
        ``(..., k)`` float32 values.
    """
    columns = torch.arange(d2.shape[-1], device=d2.device)
    key = (d2.view(torch.int32).to(torch.int64) << 32) | columns
    key = torch.topk(key, k, dim=-1, largest=False, sorted=True).values
    indices = key & 0xFFFFFFFF
    return indices, torch.gather(d2, -1, indices)


backend_max_k()  # read before any torch.compile trace needs it

knn_impls = Dispatch("knn")


@knn_impls.register(
    "backend",
    priority=30,
    supports=lambda p, q, k: _backend.enabled() and p.shape[-1] <= 3 and k <= backend_max_k(),
)
def _backend_impl(
    points: torch.Tensor, queries: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run the kNN search on the compiled backend (CUDA or CPU).

    Parameters
    ----------
    points : torch.Tensor
        Contiguous ``(B, N, D)`` float32 with ``D <= 3``.
    queries : torch.Tensor
        Contiguous ``(B, Q, D)`` float32 with ``D <= 3``.
    k : int
        Neighbor count.

    Returns
    -------
    indices : torch.Tensor
        ``(B, Q, k)`` int32, local to each cloud.
    dists : torch.Tensor
        ``(B, Q, k)`` float32 squared distances.
    """
    points, queries = _pad_to_3d(points, queries)
    b, n, q = points.shape[0], points.shape[1], queries.shape[1]
    indices = torch.empty(b, q, k, dtype=torch.int32, device=points.device)
    dists = torch.empty(b, q, k, dtype=torch.float32, device=points.device)
    args = (indices.data_ptr(), dists.data_ptr(), points.data_ptr(), queries.data_ptr(), n, q, k)
    if not points.is_cuda:
        _C.knn_fwd_cpu(*args, batch=b)
        return indices, dists
    workspace_bytes = _C.knn_workspace_size(n, q, b)
    workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device=points.device)
    _C.knn_fwd(
        *args,
        workspace.data_ptr() if workspace_bytes else 0,
        workspace_bytes,
        torch.cuda.current_stream(points.device).cuda_stream,
        points.device.index,
        batch=b,
    )
    return indices, dists


# Clouds this small are searched by brute force: a grid gains nothing.
_BRUTE_FORCE_POINTS = 2048


def _triton_supports(points: torch.Tensor, queries: torch.Tensor, k: int) -> bool:
    """
    Report whether the Triton kernel serves a call.

    Parameters
    ----------
    points : torch.Tensor
        ``(B, N, D)`` float32.
    queries : torch.Tensor
        ``(B, Q, D)`` float32.
    k : int
        Neighbour count.

    Returns
    -------
    bool
        On CUDA, with ``D <= 3`` and Triton available.
    """
    return points.is_cuda and points.shape[-1] <= 3 and _triton.available()


@knn_impls.register("triton", priority=20, supports=_triton_supports, devices=("cuda",))
def _triton_impl(
    points: torch.Tensor, queries: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Search with the Triton kernel (``torch/_triton/knn.py``).

    The kernel is fast for queries inside a large cloud's bounding box.
    Small clouds, and queries outside the box, go to the brute-force search
    instead.

    Parameters
    ----------
    points : torch.Tensor
        Contiguous ``(B, N, D)`` float32 on CUDA with ``D <= 3``.
    queries : torch.Tensor
        Contiguous ``(B, Q, D)`` float32 on CUDA with ``D <= 3``.
    k : int
        Neighbour count.

    Returns
    -------
    indices : torch.Tensor
        ``(B, Q, k)`` int32.
    dists : torch.Tensor
        ``(B, Q, k)`` float32 squared distances.
    """
    from ._triton import knn as triton_knn

    points, queries = _pad_to_3d(points, queries)
    b, q = points.shape[0], queries.shape[1]
    if points.shape[1] <= _BRUTE_FORCE_POINTS:
        small: tuple[torch.Tensor, torch.Tensor] = _native_impl(points, queries, k)
        return small
    indices = torch.full((b, q, k), -1, dtype=torch.int32, device=points.device)
    dists = torch.full((b, q, k), float("inf"), device=points.device)
    for c in range(b):
        cloud = points[c : c + 1]
        finite = points[c][torch.isfinite(points[c]).all(1)]
        if finite.shape[0] == 0:
            continue  # no neighbours: the row stays padding
        lo, hi = finite.min(0).values, finite.max(0).values
        inside = ((queries[c] >= lo) & (queries[c] <= hi)).all(1)
        for rows, search in ((inside, triton_knn.knn), (~inside, _native_impl)):
            rows = torch.nonzero(rows).squeeze(1)
            if rows.numel():
                found, d2 = search(cloud, queries[c, rows][None].contiguous(), k)
                indices[c, rows], dists[c, rows] = found[0], d2[0]
    return indices, dists


def _knn_cloud_cpu_grid(
    points: torch.Tensor, queries: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Vectorized CPU expanding-ring uniform-grid exact kNN for one cloud.

    Parameters
    ----------
    points : torch.Tensor
        ``(N, 3)`` float32 on CPU.
    queries : torch.Tensor
        ``(Q, 3)`` float32 on CPU.
    k : int
        Neighbor count, ``>= 1``.

    Returns
    -------
    indices : torch.Tensor
        ``(Q, k)`` int32, exact ``(d2, index)`` order with ``-1`` padding.
    dists : torch.Tensor
        ``(Q, k)`` float32 squared distances with ``+inf`` padding.
    """
    from ._cpu_grid import build_point_grid, expand_cells

    q_n = queries.shape[0]
    indices = torch.full((q_n, k), -1, dtype=torch.int32)
    dists = torch.full((q_n, k), float("inf"), dtype=torch.float32)
    grid = build_point_grid(points, target_per_cell=max(k, 8))
    if grid is None:
        return indices, dists

    n_finite = grid.order.shape[0]
    found = min(k, n_finite)
    q_finite = torch.isfinite(queries).all(1)
    inside = q_finite & ((queries >= grid.origin) & (queries <= grid.hi)).all(1)

    # Queries outside the bounding box fall back to chunked brute force.
    outside_rows = torch.nonzero(q_finite & ~inside, as_tuple=False).squeeze(1)
    if outside_rows.numel() > 0:
        out_i, out_d = _brute_force_native(
            points[None], queries[outside_rows][None].contiguous(), k
        )
        indices[outside_rows] = out_i[0]
        dists[outside_rows] = out_d[0]

    in_rows = torch.nonzero(inside, as_tuple=False).squeeze(1)
    if in_rows.numel() == 0:
        return indices, dists

    nx, ny, nz = grid.dims
    num_cells = nx * ny * nz
    in_q = queries[in_rows]
    q_ijk = ((in_q - grid.origin) / grid.cell).floor().long()
    q_ijk = torch.minimum(q_ijk, torch.tensor(grid.dims, dtype=torch.long) - 1).clamp(min=0)

    best_d2 = torch.full((in_rows.numel(), found), float("inf"), dtype=torch.float32)
    best_id = torch.full((in_rows.numel(), found), 0x7FFFFFFF, dtype=torch.int64)
    active = torch.arange(in_rows.numel())

    for r in range(max(grid.dims)):
        if active.numel() == 0:
            break
        ax = torch.arange(-r, r + 1)
        shell = torch.cartesian_prod(ax, ax, ax)
        if r > 0:
            shell = shell[shell.abs().amax(dim=1) == r]
        m = active.numel()
        nb = q_ijk[active][:, None, :] + shell[None, :, :]
        in_b = (
            (nb[..., 0] >= 0)
            & (nb[..., 0] < nx)
            & (nb[..., 1] >= 0)
            & (nb[..., 1] < ny)
            & (nb[..., 2] >= 0)
            & (nb[..., 2] < nz)
        )
        nb_c = nb.clamp(min=0)
        nb_cid = ((nb_c[..., 0] * ny + nb_c[..., 1]) * nz + nb_c[..., 2]).clamp(max=num_cells - 1)
        rep_lq, rep_p = expand_cells(grid.cell_start, nb_cid, in_b)
        if rep_lq.numel() > 0:
            pts_c = grid.sorted_points[rep_p]
            qry_c = in_q[active[rep_lq]]
            dx = pts_c[:, 0] - qry_c[:, 0]
            dy = pts_c[:, 1] - qry_c[:, 1]
            dz = pts_c[:, 2] - qry_c[:, 2]
            cand_d2 = dx * dx + dy * dy + dz * dz
            cand_id = grid.order[rep_p]

            q_cnt = torch.bincount(rep_lq, minlength=m)
            max_c = int(q_cnt.max())
            q_st = q_cnt.cumsum(0) - q_cnt
            lpos = torch.arange(rep_lq.numel()) - q_st.repeat_interleave(q_cnt)

            pad_d2 = torch.full((m, found + max_c), float("inf"), dtype=torch.float32)
            pad_id = torch.full((m, found + max_c), 0x7FFFFFFF, dtype=torch.int64)
            pad_d2[:, :found] = best_d2[active]
            pad_id[:, :found] = best_id[active]
            pad_d2[rep_lq, found + lpos] = cand_d2
            pad_id[rep_lq, found + lpos] = cand_id

            # Exact (d2, orig_index) tie-breaking via packed 64-bit keys.
            key = (pad_d2.view(torch.int32).to(torch.int64) << 32) | pad_id
            top_key = torch.topk(key, found, dim=1, largest=False, sorted=True).values
            best_id[active] = top_key & 0xFFFFFFFF
            best_d2[active] = (top_key >> 32).to(torch.int32).view(torch.float32)

        reach2 = (r * grid.cell) ** 2 * 0.99999
        active = active[best_d2[active, -1] >= reach2]

    indices[in_rows, :found] = torch.where(torch.isinf(best_d2), -1, best_id).to(torch.int32)
    dists[in_rows, :found] = best_d2
    return indices, dists


def _brute_force_native(
    points: torch.Tensor, queries: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Chunked brute-force exact kNN (used on small clouds and CUDA fallback).

    Parameters
    ----------
    points : torch.Tensor
        Contiguous ``(B, N, 3)`` float32.
    queries : torch.Tensor
        Contiguous ``(B, Q, 3)`` float32.
    k : int
        Neighbor count.

    Returns
    -------
    indices : torch.Tensor
        ``(B, Q, k)`` int32.
    dists : torch.Tensor
        ``(B, Q, k)`` float32 squared distances.
    """
    b, n, q = points.shape[0], points.shape[1], queries.shape[1]
    indices = torch.full((b, q, k), -1, dtype=torch.int32, device=points.device)
    dists = torch.full((b, q, k), float("inf"), dtype=torch.float32, device=points.device)
    found = min(k, n)
    if found == 0 or b == 0:
        return indices, dists
    rows = max(1, _CHUNK_ELEMENTS // (b * n))
    for start in range(0, q, rows):
        chunk = slice(start, start + rows)
        idx, d2 = _k_smallest(_squared_distances(queries[:, chunk], points), found)
        idx = torch.where(torch.isinf(d2), -1, idx)
        indices[:, chunk, :found] = idx.to(torch.int32)
        dists[:, chunk, :found] = d2
    return indices, dists


# Not inline: its query-chunk loop depends on the sizes, so the compiler would
# re-trace per shape; a forward-only search gains nothing from fusion anyway.
@knn_impls.register("native", priority=10)
def _native_impl(
    points: torch.Tensor, queries: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Search exactly: vectorized uniform grid on large CPU clouds, else brute force.

    Squared distances ``dx*dx + dy*dy + dz*dz`` with ``d = p - q``,
    ascending, ties broken by the lower point index, non-finite points
    never matched, ``-1`` / ``+inf`` padding when fewer than k points
    qualify.

    Parameters
    ----------
    points : torch.Tensor
        Contiguous ``(B, N, 3)`` float32.
    queries : torch.Tensor
        Contiguous ``(B, Q, 3)`` float32.
    k : int
        Neighbor count.

    Returns
    -------
    indices : torch.Tensor
        ``(B, Q, k)`` int32, local to each cloud.
    dists : torch.Tensor
        ``(B, Q, k)`` float32 squared distances.
    """
    b, n, q = points.shape[0], points.shape[1], queries.shape[1]
    if not points.is_cuda and n > _BRUTE_FORCE_POINTS and b > 0 and q > 0:
        indices = torch.full((b, q, k), -1, dtype=torch.int32)
        dists = torch.full((b, q, k), float("inf"), dtype=torch.float32)
        for c in range(b):
            indices[c], dists[c] = _knn_cloud_cpu_grid(points[c], queries[c], k)
        return indices, dists
    return _brute_force_native(points, queries, k)


def _run(points: torch.Tensor, queries: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Validate a call and run the selected implementation.

    Parameters
    ----------
    points : torch.Tensor
        Reference points, shape ``(*batch, N, 3)`` float32.
    queries : torch.Tensor
        Query points, shape ``(*batch, Q, 3)`` float32.
    k : int
        Neighbor count.

    Returns
    -------
    indices : torch.Tensor
        Int32 ``[*batch, Q, k]`` neighbor indices sorted by distance.
    dists : torch.Tensor
        Float32 ``[*batch, Q, k]`` squared distances.
    """
    _validate(points, queries, k)
    pts, qry, _ = _flatten_batch(points, queries)
    indices, dists = knn_impls(pts, qry, k)
    (out_shape, _), _ = KNN.abstract_eval(tuple(queries.shape), k)
    return indices.reshape(out_shape), dists.reshape(out_shape)


@torch.library.custom_op("physicsnemo_ops::knn", mutates_args=(), device_types="cuda")
def _knn_op(
    points: torch.Tensor, queries: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run the CUDA kNN custom operator.

    Parameters
    ----------
    points : torch.Tensor
        Reference points, shape ``(*batch, N, 3)`` float32.
    queries : torch.Tensor
        Query points, shape ``(*batch, Q, 3)`` float32.
    k : int
        Neighbor count, ``>= 1``.

    Returns
    -------
    indices : torch.Tensor
        Int32 ``[*batch, Q, k]`` neighbor indices sorted by distance.
    dists : torch.Tensor
        Float32 ``[*batch, Q, k]`` squared distances.
    """
    return _run(points, queries, k)


@_knn_op.register_kernel("cpu")
def _(points, queries, k):
    """CPU kernel for ``physicsnemo_ops::knn``."""
    return _run(points, queries, k)


@_knn_op.register_fake
def _(points, queries, k):
    """Fake-tensor shape inference rule for torch.compile."""
    (out_shape, indices_dtype), (_, dists_dtype) = KNN.abstract_eval(tuple(queries.shape), k)
    return (
        queries.new_empty(out_shape, dtype=torch_dtype(indices_dtype)),
        queries.new_empty(out_shape, dtype=torch_dtype(dists_dtype)),
    )


@_knn_op.register_vmap
def _(info, in_dims, points, queries, k):
    """Vmap rule: fold the mapped dim into the op's leading batch dims."""
    points_dim, queries_dim, _ = tuple(in_dims) + (None,) * (3 - len(in_dims))
    if points_dim is None and queries_dim is None:
        return _knn_op(points, queries, k), (None, None)
    if points_dim is None:
        points = points.unsqueeze(0).expand(info.batch_size, *points.shape)
    else:
        points = points.movedim(points_dim, 0)
    if queries_dim is None:
        queries = queries.unsqueeze(0).expand(info.batch_size, *queries.shape)
    else:
        queries = queries.movedim(queries_dim, 0)
    return _knn_op(points.contiguous(), queries.contiguous(), k), (0, 0)


def knn(
    points: Float[torch.Tensor, "*batch n_points 3"],
    queries: Float[torch.Tensor, "*batch n_queries 3"],
    k: int,
) -> tuple[Int[torch.Tensor, "*batch n_queries k"], Float[torch.Tensor, "*batch n_queries k"]]:
    """
    Find the k nearest reference points to every query (exact, 3D float32).

    Exact search: indices ascend by distance with ties broken by lowest
    index (deterministic). When ``N < k``, trailing entries are ``-1`` /
    ``+inf``. Leading batch dims (shared by both clouds) hold independent
    point clouds; indices are local to each cloud.

    Parameters
    ----------
    points : Float[torch.Tensor, "*batch n_points 3"]
        Reference point cloud(s), float32.
    queries : Float[torch.Tensor, "*batch n_queries 3"]
        Query point cloud(s), float32, same device and batch shape.
    k : int
        Neighbor count, ``k >= 1``. The backend serves ``k`` up to its limit;
        larger ``k`` runs on the Triton or native implementation.

    Returns
    -------
    indices : Int[torch.Tensor, "*batch n_queries k"]
        Neighbor indices into the matching ``points`` cloud, sorted
        ascending by distance.
    dists : Float[torch.Tensor, "*batch n_queries k"]
        SQUARED distances (take ``.sqrt()`` for Euclidean).

    Notes
    -----
    Discrete and non-differentiable (forward-only). Deterministic: each
    cloud's rows are bit-identical to an unbatched call on that cloud. Runs
    on the compiled backend when it serves the call; otherwise falls back to
    the Triton or native implementation in this package.
    """
    # Route through the custom op only when a dispatch feature is in play
    # (see torch/_dispatch.py for the gate rationale). requires_grad is
    # deliberately NOT a gate here: knn is discrete/forward-only, its outputs
    # (indices + squared distances) exist for indexing, and gradients flow
    # through whatever you gather with the indices — not through knn. Both
    # outputs are correctly non-differentiable on the eager path.
    if torch.compiler.is_compiling():
        _validate(points, queries, k)
        traced: tuple[torch.Tensor, torch.Tensor] = traced_call(
            knn_impls, _knn_op, points, queries, k
        )
        return traced
    if (
        _jit_is_tracing()
        or type(points) is not torch.Tensor
        or type(queries) is not torch.Tensor
        or not points.is_cuda
        or _functorch_active()
        or _dispatch_mode_depth() > 0
        or torch.overrides.has_torch_function((points, queries))
    ):
        out: tuple[torch.Tensor, torch.Tensor] = _knn_op(points, queries, k)
        return out
    return _run(points, queries, k)
