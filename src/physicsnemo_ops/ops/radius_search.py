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

"""
Abstract definition of capped, three-dimensional radius search.

``radius_search(points[..., N, 3], queries[..., Q, 3], radius, K)`` returns
``(indices[..., Q, K], counts[..., Q])``. For each query, only the prefix
``indices[..., query, :counts[..., query]]`` is valid; the remaining slots
are zero padding. ``counts`` is saturated at ``K`` and therefore does not
distinguish exactly ``K`` neighbors from a truncated result.

Neighbor order is unspecified. When more than ``K`` points lie within the
radius, the returned subset is a pseudo-random sample of them chosen per
``sample`` (``"points"`` follows the input density, ``"volume"`` spreads the
picks over the ball). Points exactly on the radius are included. Selection is
discrete and non-differentiable; framework frontends can compose
differentiable point gathers or distances from the returned indices and
counts.
"""

from __future__ import annotations

import math
import numbers

from physicsnemo_ops._core.array import ArraySpec, same_device
from physicsnemo_ops._core.dtypes import DType, dtype_name
from physicsnemo_ops._core.registry import OpDef, register

SAMPLE_MODES: dict[str, int] = {"points": 0, "volume": 1}
"""How the returned subset is chosen when more than K points qualify.

``"points"``: every qualifying point is equally likely (follows the input
density). ``"volume"``: picks are spread over the ball's volume. The values
are the integer codes the backend takes.
"""


def sample_mode_code(sample: str) -> int:
    """
    Map a ``sample`` keyword to its integer code.

    Parameters
    ----------
    sample : str
        One of the keys of :data:`SAMPLE_MODES`.

    Returns
    -------
    int
        Sample mode code.

    Raises
    ------
    ValueError
        If ``sample`` is not a known mode.
    """
    try:
        return SAMPLE_MODES[sample]
    except (KeyError, TypeError):
        raise ValueError(
            f"radius_search: sample must be one of {sorted(SAMPLE_MODES)}, got {sample!r}"
        ) from None


def normalize_shape(shape: tuple[int, ...]) -> tuple[int, int, bool]:
    """
    Normalize an unbatched or batched point-cloud shape.

    Parameters
    ----------
    shape : tuple of int
        Shape ``(N, 3)`` or ``(B, N, 3)``.

    Returns
    -------
    batch_size : int
        Normalized batch size.
    num_rows : int
        Number of points or queries per batch item.
    was_unbatched : bool
        Whether ``shape`` was rank two.

    Raises
    ------
    ValueError
        If the shape is not rank two or three with a trailing extent of 3.
    """
    if len(shape) == 2 and shape[1] >= 1:
        return 1, shape[0], True
    if len(shape) == 3 and shape[2] >= 1:
        return shape[0], shape[1], False
    raise ValueError(f"radius_search: expected shape (N, D) or (B, N, D) with D >= 1, got {shape}")


def _abstract_eval(
    queries_shape: tuple[int, ...], max_neighbors: int
) -> tuple[tuple[tuple[int, ...], DType], tuple[tuple[int, ...], DType]]:
    """
    Compute radius-search output shapes and dtypes.

    Parameters
    ----------
    queries_shape : tuple of int
        Query point-cloud shape, ``(Q, 3)`` or ``(B, Q, 3)``.
    max_neighbors : int
        Maximum number of stored neighbors per query.

    Returns
    -------
    tuple
        Pair ``((indices_shape, DType.INT32), (counts_shape, DType.INT32))``:
        ``(*batch, Q, max_neighbors)`` and ``(*batch, Q)``.
    """
    counts_shape = tuple(queries_shape[:-1])
    return ((*counts_shape, max_neighbors), DType.INT32), (counts_shape, DType.INT32)


def _validate_inputs(
    points: ArraySpec,
    queries: ArraySpec,
    radius: float,
    op_name: str,
) -> None:
    """
    Validate the inputs shared by ``radius_search`` and ``radius_search_csr``.

    Parameters
    ----------
    points : ArraySpec
        Reference points, shape ``(N, 3)`` or ``(B, N, 3)``.
    queries : ArraySpec
        Query points, shape ``(Q, 3)`` or ``(B, Q, 3)``.
    radius : float
        Positive finite search radius.
    op_name : str
        Op name for error messages.

    Raises
    ------
    TypeError
        If an input dtype is unsupported.
    ValueError
        If shapes, devices, contiguity, or ``radius`` are invalid.
    """
    points_batch, _, points_unbatched = normalize_shape(tuple(points.shape))
    queries_batch, _, queries_unbatched = normalize_shape(tuple(queries.shape))
    if points_unbatched != queries_unbatched:
        raise ValueError(f"{op_name}: points and queries must both be rank 2 or both be rank 3")
    if points_batch != queries_batch:
        raise ValueError(f"{op_name}: points and queries batch sizes must match")
    if points.shape[-1] != queries.shape[-1]:
        raise ValueError(
            f"{op_name}: points and queries must share the coordinate dim, got "
            f"{points.shape[-1]} and {queries.shape[-1]}"
        )
    if points.dtype not in (DType.FLOAT32,):
        raise TypeError(f"{op_name}: points must be float32, got {dtype_name(points.dtype)}")
    if queries.dtype != points.dtype:
        raise TypeError(
            f"{op_name}: queries dtype {dtype_name(queries.dtype)} must match points {dtype_name(points.dtype)}"
        )
    if not points.is_c_contiguous() or not queries.is_c_contiguous():
        raise ValueError(f"{op_name}: points and queries must be C-contiguous")
    if not same_device(points, queries):
        raise ValueError(f"{op_name}: points and queries must be on the same device")
    is_number = isinstance(radius, numbers.Real) and not isinstance(radius, bool)
    if not is_number or not math.isfinite(radius) or radius <= 0:
        raise ValueError(f"{op_name}: radius must be a positive finite number")


def _validate(
    points: ArraySpec,
    queries: ArraySpec,
    radius: float,
    max_neighbors: int,
    sample: str = "points",
) -> None:
    """
    Validate capped radius-search arguments.

    Parameters
    ----------
    points : ArraySpec
        Reference points, shape ``(N, 3)`` or ``(B, N, 3)``.
    queries : ArraySpec
        Query points, shape ``(Q, 3)`` or ``(B, Q, 3)``.
    radius : float
        Positive finite search radius.
    max_neighbors : int
        Positive maximum number of neighbors stored per query.
    sample : str, optional
        One of the keys of :data:`SAMPLE_MODES`.

    Raises
    ------
    TypeError
        If an input dtype or the type of ``max_neighbors`` is unsupported.
    ValueError
        If shapes, devices, contiguity, scalar arguments, or ``sample`` are
        invalid.
    """
    _validate_inputs(points, queries, radius, "radius_search")
    if not isinstance(max_neighbors, int) or isinstance(max_neighbors, bool):
        raise TypeError("radius_search: max_neighbors must be an int")
    if max_neighbors <= 0:
        raise ValueError("radius_search: max_neighbors must be positive")
    sample_mode_code(sample)


def _validate_csr(points: ArraySpec, queries: ArraySpec, radius: float) -> None:
    """
    Validate unbounded CSR radius-search arguments.

    Parameters
    ----------
    points : ArraySpec
        Reference points, shape ``(N, 3)`` or ``(B, N, 3)``.
    queries : ArraySpec
        Query points, shape ``(Q, 3)`` or ``(B, Q, 3)``.
    radius : float
        Positive finite search radius.

    Raises
    ------
    TypeError
        If an input dtype is unsupported.
    ValueError
        If shapes, devices, contiguity, or ``radius`` are invalid.
    """
    _validate_inputs(points, queries, radius, "radius_search_csr")


def _abstract_eval_csr(
    queries_shape: tuple[int, ...], num_edges: int = -1
) -> tuple[tuple[tuple[int, ...], DType], tuple[tuple[int, ...], DType]]:
    """
    Compute unbounded CSR radius-search output shapes and dtypes.

    Parameters
    ----------
    queries_shape : tuple of int
        Query point-cloud shape, ``(Q, 3)`` or ``(B, Q, 3)``.
    num_edges : int, optional
        Total hit count ``E`` when known, or ``-1`` for data-dependent.

    Returns
    -------
    tuple
        ``(((num_edges,), DType.INT32), ((B * Q + 1,), DType.INT32))``.
    """
    batch, num_queries, _ = normalize_shape(queries_shape)
    return ((num_edges,), DType.INT32), ((batch * num_queries + 1,), DType.INT32)


def _workspace_bytes(batch_size: int, num_points: int, num_queries: int, device: int = -1) -> int:
    """
    Query the backend workspace requirement.

    Parameters
    ----------
    batch_size : int
        Number of point-cloud batches.
    num_points : int
        Points per batch item.
    num_queries : int
        Queries per batch item.
    device : int
        CUDA device ordinal to size for (-1 = current device).

    Returns
    -------
    int
        Required workspace size in bytes.
    """
    from physicsnemo_ops import _C

    return int(_C.radius_search_workspace_size(batch_size, num_points, num_queries, device))


RADIUS_SEARCH = register(
    OpDef(
        name="radius_search",
        data_dtypes=(DType.FLOAT32,),
        index_dtypes=(DType.INT32,),
        abstract_eval=_abstract_eval,
        validate=_validate,
        workspace_bytes=_workspace_bytes,
        notes=__doc__ or "",
    )
)

RADIUS_SEARCH_CSR = register(
    OpDef(
        name="radius_search_csr",
        data_dtypes=(DType.FLOAT32,),
        index_dtypes=(DType.INT32,),
        abstract_eval=_abstract_eval_csr,
        validate=_validate_csr,
        notes=(
            "Unbounded three-dimensional radius search in CSR layout: "
            "radius_search_csr(points[(B,) N, 3] f32, queries[(B,) Q, 3] f32, radius) "
            "-> (indices[E] i32, offsets[B * Q + 1] i32). "
            "Query (b, q) owns indices[offsets[b * Q + q] : offsets[b * Q + q + 1]], "
            "with flat point indices b * N + p. Allocates indices after counting, "
            "which synchronizes the host once on CUDA."
        ),
    )
)
