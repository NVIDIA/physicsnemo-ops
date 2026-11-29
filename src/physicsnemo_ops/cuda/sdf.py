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

"""Generic CUDA frontend for signed distance to a triangle mesh."""

from __future__ import annotations

import math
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
from physicsnemo_ops.ops.sdf import (
    DEFAULT_ACCURACY,
    DEFAULT_THRESHOLD,
    SDF_BUILD,
    SDF_QUERY,
    SIGNED_DISTANCE_FIELD,
    SdfStructure,
    describe_structure,
    sign_mode_code,
)

from . import _via_torch


def sdf_build(vertices: Any, faces: Any, *, stream: int | None = None) -> SdfStructure:
    """
    Build the query structure of a triangle mesh for ``sdf_query``.

    Parameters
    ----------
    vertices : array-like (CUDA)
        ``[V, 3]`` float32; any object exposing ``__cuda_array_interface__``
        or ``__dlpack__``.
    faces : array-like (CUDA)
        ``[F, 3]`` int32, or int64 for arrays with ``astype`` (converted to
        int32).
    stream : int, optional
        Raw cudaStream_t to launch on (defaults to the producer's stream).

    Returns
    -------
    SdfStructure
        Plain arrays of the producing framework. ``flags`` counts out-of-range
        face indices, degenerate faces, boundary edges and non-manifold edges.
        ``data`` holds the backend's arrays: they are opaque, do not index
        into them. It is empty without the backend.
    """
    launch_stream = stream if stream is not None else resolve_stream(vertices)
    vv = as_device_view(vertices, launch_stream)
    fv = as_device_view(faces, launch_stream)
    SDF_BUILD.validate(vv, fv, casts=hasattr(faces, "astype"))
    if fv.dtype == DType.INT64:
        faces = faces.astype("int32")
        fv = as_device_view(faces, launch_stream)
    if not _backend.enabled():
        return SdfStructure(*_via_torch.call_op("sdf_build", vertices, faces, stream=launch_stream))
    v, f = vv.shape[0], fv.shape[0]
    workspace_bytes = _C.sdf_build_workspace_size(v, f)
    with launch_on(vertices, launch_stream):
        layout = SDF_BUILD.abstract_eval(v, f, vv.dtype)
        built = [allocate_like(vertices, shape, dt) for shape, dt in layout]
        workspace = allocate_workspace_like(vertices, workspace_bytes)
        ptrs = [vv.ptr, fv.ptr] + [as_device_view(b, launch_stream).ptr for b in built]
        _C.sdf_build(
            ptrs,
            v,
            f,
            int(vv.dtype),
            workspace=as_device_view(workspace, launch_stream).ptr if workspace_bytes else 0,
            workspace_bytes=workspace_bytes,
            stream=launch_stream,
            device=vv.device_id,
        )
    *data, flags = built
    return SdfStructure(vertices, faces, flags, tuple(data))


def sdf_query(
    structure: SdfStructure,
    points: Any,
    *,
    max_dist: float = math.inf,
    sign: str = "pseudo_normal",
    accuracy: float = DEFAULT_ACCURACY,
    threshold: float = DEFAULT_THRESHOLD,
    return_feature: bool = False,
    stream: int | None = None,
) -> tuple[Any, ...]:
    """
    Signed distance from points to the mesh behind ``structure``.

    Parameters
    ----------
    structure : SdfStructure
        Output of ``sdf_build``. Its arrays are in the framework of ``points``.
    points : array-like (CUDA)
        Query points, ``[..., 3]``; leading dimensions are kept. Converted to
        the structure's dtype. An array without ``astype`` must already have
        that dtype.
    max_dist : float, optional
        Queries with no triangle strictly closer than this miss (``sdf = NaN``,
        ``closest = NaN``, ``face = -1``). ``inf`` never misses.
    sign : str, optional
        ``"pseudo_normal"`` (default; exact for watertight, consistently
        oriented meshes), ``"winding_number"`` (robust for open meshes), or
        ``"none"`` (unsigned distance).
    accuracy : float, optional
        Winding-number accuracy; higher is more accurate.
    threshold : float, optional
        Winding number above which a point is inside.
    return_feature : bool, optional
        Also return the closest-feature code (0 face, 1..3 edge, 4..6 vertex,
        -1 miss).
    stream : int, optional
        Raw cudaStream_t to launch on.

    Returns
    -------
    sdf : array-like (CUDA)
        ``[...]`` float32, negative inside; NaN on a miss.
    closest : array-like (CUDA)
        ``[..., 3]`` float32.
    face : array-like (CUDA)
        ``[...]`` int64, -1 on a miss.
    feature : array-like (CUDA)
        ``[...]`` int32 closest-feature code (0 face, 1..3 edge, 4..6 vertex, -1 miss).
        Only when ``return_feature``.
    """
    launch_stream = stream if stream is not None else resolve_stream(points)
    # Checks that it is an SdfStructure before anything reads it.
    views = describe_structure(structure, lambda a: as_device_view(a, launch_stream))
    vertices, data = structure.vertices, structure.data
    pv = as_device_view(points, launch_stream)
    SDF_QUERY.validate(
        views, pv, max_dist, sign, accuracy, threshold, casts=hasattr(points, "astype")
    )
    if pv.dtype != views.vertices.dtype:  # as torch and JAX do
        points = points.astype(vertices.dtype)
        pv = as_device_view(points, launch_stream)
    # A structure without data was built without the backend: torch's native
    # query serves it (it reads only the mesh).
    if not (_backend.enabled() and data):
        return _via_torch.call_op(  # type: ignore[no-any-return]
            "sdf_query",
            structure,
            points,
            max_dist=max_dist,
            sign=sign,
            accuracy=accuracy,
            threshold=threshold,
            return_feature=return_feature,
            stream=launch_stream,
        )
    q = pv.numel // 3  # leading dims fold: the points are C-contiguous
    v, f = views.vertices.shape[0], views.faces.shape[0]
    workspace_bytes = _C.sdf_query_workspace_size(q)
    with launch_on(points, launch_stream):
        sdf, closest, face, feature = (
            allocate_like(points, shape, dt)
            for shape, dt in SDF_QUERY.abstract_eval(tuple(pv.shape), pv.dtype)
        )
        if q > 0:
            workspace = allocate_workspace_like(points, workspace_bytes)
            _C.sdf_query(
                [view.ptr for view in (views.vertices, views.faces, *views.data, views.flags)],
                v,
                f,
                int(pv.dtype),
                pv.ptr,
                q,
                float(max_dist) if math.isfinite(max_dist) else -1.0,
                sign_mode_code(sign),
                float(accuracy),
                float(threshold),
                as_device_view(sdf, launch_stream).ptr,
                as_device_view(closest, launch_stream).ptr,
                as_device_view(face, launch_stream).ptr,
                as_device_view(feature, launch_stream).ptr,
                as_device_view(workspace, launch_stream).ptr if workspace_bytes else 0,
                workspace_bytes,
                launch_stream,
                pv.device_id,
            )
    return (sdf, closest, face, feature) if return_feature else (sdf, closest, face)


def signed_distance_field(
    vertices: Any,
    faces: Any,
    points: Any,
    *,
    max_dist: float = math.inf,
    sign: str = "pseudo_normal",
    accuracy: float = DEFAULT_ACCURACY,
    threshold: float = DEFAULT_THRESHOLD,
    stream: int | None = None,
) -> tuple[Any, Any, Any]:
    """
    One-shot signed distance field: ``sdf_build`` followed by ``sdf_query``.

    Parameters
    ----------
    vertices : array-like (CUDA)
        Mesh vertices, ``[V, 3]``, of any float dtype. The field is computed in
        float32 (float64 for float64 vertices in host memory).
    faces : array-like (CUDA)
        Triangle vertex indices, ``[F, 3]`` or flat ``[3 F]``, int32 or int64.
    points : array-like (CUDA)
        Query points, ``[..., 3]``, of any float dtype; ``sdf`` and ``closest``
        are returned in it. An array without ``astype`` must already have that
        dtype.
    max_dist : float, optional
        Queries with no triangle strictly closer than this miss (``sdf = NaN``,
        ``closest = NaN``, ``face = -1``). ``inf`` never misses.
    sign : str, optional
        ``"pseudo_normal"`` (default; exact for watertight, consistently
        oriented meshes), ``"winding_number"`` (robust for open meshes), or
        ``"none"`` (unsigned distance).
    accuracy : float, optional
        Winding-number accuracy; higher is more accurate.
    threshold : float, optional
        Winding number above which a point is inside.
    stream : int, optional
        Raw cudaStream_t to launch on.

    Returns
    -------
    tuple of array-like (CUDA)
        ``(sdf [...], closest [..., 3], face [...])``.

    Notes
    -----
    Runs through the torch frontend. To query one mesh many times, call
    ``sdf_build`` once and ``sdf_query`` per point set.
    """
    launch_stream = stream if stream is not None else resolve_stream(points)
    SIGNED_DISTANCE_FIELD.validate(
        *(as_device_view(a, launch_stream) for a in (vertices, faces, points)),
        max_dist,
        sign,
        accuracy,
        threshold,
    )
    return _via_torch.call_op(  # type: ignore[no-any-return]
        "signed_distance_field",
        vertices,
        faces,
        points,
        max_dist=max_dist,
        sign=sign,
        accuracy=accuracy,
        threshold=threshold,
        stream=launch_stream,
    )
