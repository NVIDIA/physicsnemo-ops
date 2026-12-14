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

"""PyTorch frontend for greedy farthest-point sampling (forward-only)."""

from __future__ import annotations

import math

from jaxtyping import Float, Int

import torch
from physicsnemo_ops._core.dispatch import Dispatch
from physicsnemo_ops.ops.farthest_point_sampling import FARTHEST_POINT_SAMPLING

from . import _triton
from ._dispatch import _dispatch_mode_depth, _functorch_active, _jit_is_tracing, traced_call
from ._spec import spec, torch_dtype


def _validate(points: torch.Tensor, num_samples: int, start: torch.Tensor | None = None) -> None:
    """
    Validate farthest-point-sampling arguments against the op definition.

    Parameters
    ----------
    points : torch.Tensor
        Point clouds.
    num_samples : int
        Samples per cloud.
    start : torch.Tensor or None, optional
        Initial point index per cloud.

    Raises
    ------
    TypeError
        If the definition rejects a type.
    ValueError
        If the definition rejects a shape, device, or value.
    """
    FARTHEST_POINT_SAMPLING.validate(
        spec(points), num_samples, None if start is None else spec(start)
    )


def _flatten_batch(
    points: torch.Tensor, start: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Fold leading batch dims into one and make the inputs contiguous.

    Parameters
    ----------
    points : torch.Tensor
        Point clouds, shape ``(*batch, N, D)``.
    start : torch.Tensor or None, optional
        Initial point index per cloud, shape ``(*batch,)``.

    Returns
    -------
    points : torch.Tensor
        Contiguous ``(B, N, D)``.
    start : torch.Tensor or None
        Contiguous ``(B,)`` or None.
    """
    # Explicit batch size: reshape(-1, ...) cannot infer an empty batch.
    batch = math.prod(points.shape[:-2])
    pts = points.reshape(batch, *points.shape[-2:]).contiguous()
    st = None if start is None else start.reshape(batch).contiguous()
    return pts, st


farthest_point_sampling_impls = Dispatch("farthest_point_sampling")

# 3-D clouds above this size use the grid kernel; below it, updating every
# point at every step is faster than building and walking a grid.
_GRID_POINTS = 8192


def _triton_supports(
    points: torch.Tensor, num_samples: int, start: torch.Tensor | None = None
) -> bool:
    """
    Report whether the Triton kernels serve a call.

    Parameters
    ----------
    points : torch.Tensor
        ``(B, N, D)`` float32.
    num_samples : int
        Samples per cloud.
    start : torch.Tensor or None, optional
        ``(B,)`` initial index per cloud.

    Returns
    -------
    bool
        On CUDA, with Triton available.
    """
    return points.is_cuda and _triton.available()


@farthest_point_sampling_impls.register(
    "triton", priority=20, supports=_triton_supports, devices=("cuda",)
)
def _triton_impl(
    points: torch.Tensor, num_samples: int, start: torch.Tensor | None = None
) -> torch.Tensor:
    """
    Sample with the Triton kernels (``torch/_triton/farthest_point_sampling.py``).

    Large 3-D clouds use the grid kernel, one cloud at a time. Everything
    else uses the brute kernel, which runs the clouds of a batch in parallel.

    Parameters
    ----------
    points : torch.Tensor
        Contiguous ``(B, N, D)`` float32 on CUDA.
    num_samples : int
        Samples per cloud.
    start : torch.Tensor or None, optional
        Contiguous ``(B,)`` int32 or int64 initial index per cloud.

    Returns
    -------
    torch.Tensor
        ``(B, num_samples)`` int32 indices.
    """
    from ._triton import farthest_point_sampling as kernels

    if points.shape[2] != 3 or points.shape[1] <= _GRID_POINTS:
        return kernels.brute(points, num_samples, start)
    rows = []
    for i, cloud in enumerate(points):
        cloud_start = None if start is None else start[i : i + 1]
        found = kernels.grid(cloud, num_samples, cloud_start)
        # No grid for NaN / inf coordinates (unspecified result, see the op).
        rows.append(
            kernels.brute(cloud[None], num_samples, cloud_start)[0] if found is None else found[0]
        )
    return torch.stack(rows) if rows else points.new_empty((0, num_samples), dtype=torch.int32)


# Not inline: the loop length is num_samples, so the compiler would unroll
# it and re-trace per value.
@farthest_point_sampling_impls.register("native", priority=10)
def _native_impl(
    points: torch.Tensor, num_samples: int, start: torch.Tensor | None = None
) -> torch.Tensor:
    """
    Sample with the plain loop: one pass over all points per sample.

    Parameters
    ----------
    points : torch.Tensor
        Contiguous ``(B, N, D)`` float32.
    num_samples : int
        Samples per cloud.
    start : torch.Tensor or None, optional
        Contiguous ``(B,)`` int32 or int64 initial index per cloud.

    Returns
    -------
    torch.Tensor
        ``(B, num_samples)`` int32 indices.
    """
    b, n, dim = points.shape
    device = points.device
    selected = torch.empty(b, num_samples, dtype=torch.int32, device=device)
    min_dist = torch.full((b, n), float("inf"), device=device)
    current = (
        torch.zeros(b, dtype=torch.long, device=device) if start is None else start.to(torch.long)
    )
    clouds = torch.arange(b, device=device)
    for i in range(num_samples):
        selected[:, i] = current
        if i + 1 == num_samples:
            break
        centre = points[clouds, current]
        # Summed axis by axis so every implementation rounds the same way.
        dist = torch.zeros(b, n, device=device)
        for axis in range(dim):
            diff = points[:, :, axis] - centre[:, axis, None]
            dist += diff * diff
        min_dist = torch.minimum(min_dist, dist)
        current = torch.argmax(min_dist, dim=1)  # the first of equal maxima
    return selected


def _run(points: torch.Tensor, num_samples: int, start: torch.Tensor | None = None) -> torch.Tensor:
    """
    Validate a call and run the selected implementation.

    Parameters
    ----------
    points : torch.Tensor
        Point clouds, shape ``(*batch, N, D)`` float32.
    num_samples : int
        Samples per cloud.
    start : torch.Tensor or None, optional
        Initial point index per cloud, shape ``(*batch,)``.

    Returns
    -------
    torch.Tensor
        Int32 ``[*batch, num_samples]`` indices.
    """
    _validate(points, num_samples, start)
    pts, st = _flatten_batch(points, start)
    indices: torch.Tensor = farthest_point_sampling_impls(pts, num_samples, st)
    out_shape, _ = FARTHEST_POINT_SAMPLING.abstract_eval(tuple(points.shape), num_samples)
    return indices.reshape(out_shape)


@torch.library.custom_op(
    "physicsnemo_ops::farthest_point_sampling", mutates_args=(), device_types="cuda"
)
def _farthest_point_sampling_op(
    points: torch.Tensor, num_samples: int, start: torch.Tensor | None = None
) -> torch.Tensor:
    """
    Run the CUDA farthest-point-sampling custom operator.

    Parameters
    ----------
    points : torch.Tensor
        Point clouds, shape ``(*batch, N, D)`` float32.
    num_samples : int
        Samples per cloud.
    start : torch.Tensor or None, optional
        Initial point index per cloud, shape ``(*batch,)``.

    Returns
    -------
    torch.Tensor
        Int32 ``[*batch, num_samples]`` indices.
    """
    return _run(points, num_samples, start)


@_farthest_point_sampling_op.register_kernel("cpu")
def _(points, num_samples, start=None):
    """CPU kernel for ``physicsnemo_ops::farthest_point_sampling``."""
    return _run(points, num_samples, start)


@_farthest_point_sampling_op.register_fake
def _(points, num_samples, start=None):
    """Fake-tensor shape inference rule for torch.compile."""
    out_shape, dtype = FARTHEST_POINT_SAMPLING.abstract_eval(tuple(points.shape), num_samples)
    return points.new_empty(out_shape, dtype=torch_dtype(dtype))


@_farthest_point_sampling_op.register_vmap
def _(info, in_dims, points, num_samples, start=None):
    """Vmap rule: fold the mapped dim into the op's leading batch dims."""
    points_dim, _, start_dim = tuple(in_dims) + (None,) * (3 - len(in_dims))
    if points_dim is None and start_dim is None:
        return _farthest_point_sampling_op(points, num_samples, start), None
    if points_dim is None:
        points = points.unsqueeze(0).expand(info.batch_size, *points.shape)
    else:
        points = points.movedim(points_dim, 0)
    if start is not None:
        if start_dim is None:
            start = start.unsqueeze(0).expand(info.batch_size, *start.shape)
        else:
            start = start.movedim(start_dim, 0)
        start = start.contiguous()
    return _farthest_point_sampling_op(points.contiguous(), num_samples, start), 0


def farthest_point_sampling(
    points: Float[torch.Tensor, "*batch n_points dim"],
    num_samples: int,
    start: Int[torch.Tensor, "*batch"] | None = None,
) -> Int[torch.Tensor, "*batch num_samples"]:
    """
    Pick ``num_samples`` points of each cloud that are far from each other.

    Greedy: the first sample is ``start`` (point 0 when ``start`` is
    ``None``), and each next sample is the point whose squared distance to
    the nearest sample so far is largest (ties go to the lowest index).
    Leading batch dims hold independent point clouds; indices are local to
    each cloud.

    Parameters
    ----------
    points : Float[torch.Tensor, "*batch n_points dim"]
        Point cloud(s), float32, finite. Any ``dim >= 1``.
    num_samples : int
        Samples per cloud, ``1 <= num_samples <= n_points``.
    start : Int[torch.Tensor, "*batch"] or None, optional
        Initial point index per cloud, int32 or int64, in ``[0, n_points)``,
        on the same device as ``points``. Defaults to point 0.

    Returns
    -------
    Int[torch.Tensor, "*batch num_samples"]
        Int32 indices into the matching cloud, in the order they were picked.

    Notes
    -----
    Discrete and non-differentiable (forward-only). Deterministic: every
    implementation returns the same indices, and each cloud's row equals an
    unbatched call on that cloud. NaN or inf coordinates and out-of-range
    ``start`` values are not checked and give an unspecified result. Once
    every distinct point is taken, the remaining samples repeat point 0.

    On CUDA this runs Triton kernels: a grid-pruned one for large 3-D clouds
    (work grows like ``N log(num_samples)``), and one that updates every
    point per sample otherwise. Elsewhere it is a loop of torch operations.
    """
    # Same gate as knn: the custom op only when a dispatch feature is in
    # play (see torch/_dispatch.py). The result is indices, so
    # requires_grad is not a reason to take it.
    if torch.compiler.is_compiling():
        _validate(points, num_samples, start)
        traced: torch.Tensor = traced_call(
            farthest_point_sampling_impls, _farthest_point_sampling_op, points, num_samples, start
        )
        return traced
    tensors = (points,) if start is None else (points, start)
    if (
        _jit_is_tracing()
        or any(type(t) is not torch.Tensor for t in tensors)
        or not points.is_cuda
        or _functorch_active()
        or _dispatch_mode_depth() > 0
        or torch.overrides.has_torch_function(tensors)
    ):
        out: torch.Tensor = _farthest_point_sampling_op(points, num_samples, start)
        return out
    return _run(points, num_samples, start)
