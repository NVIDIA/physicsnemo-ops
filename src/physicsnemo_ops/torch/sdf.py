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

"""PyTorch frontend for signed distance to a triangle mesh (build once, query many)."""

from __future__ import annotations

import math
from collections.abc import Sequence

from jaxtyping import Float, Int

import torch
from physicsnemo_ops import _C, _backend
from physicsnemo_ops._core.array import ArraySpec
from physicsnemo_ops._core.dispatch import Dispatch
from physicsnemo_ops.ops.sdf import (
    DEFAULT_ACCURACY,
    DEFAULT_THRESHOLD,
    FEATURE_EDGE0,
    FEATURE_FACE,
    FEATURE_VERTEX0,
    SDF_BUILD,
    SDF_QUERY,
    SIGNED_DISTANCE_FIELD,
    SdfStructure,
    backend_built,
    describe_structure,
    field_dtype,
    sign_mode_code,
)

from . import _sdf_native, _triton
from ._dispatch import needs_dispatcher
from ._spec import dtype_code, spec, torch_dtype


def sdf_build(
    vertices: Float[torch.Tensor, "n_vertices 3"],
    faces: Int[torch.Tensor, "n_faces 3"],
) -> SdfStructure:
    """
    Build the query structure of a triangle mesh for ``sdf_query``.

    The structure is stored as plain tensors on the mesh's device. Build once
    and query any number of point sets; to move the structure to another
    device, move every tensor in it.

    Parameters
    ----------
    vertices : Float[torch.Tensor, "n_vertices 3"]
        Mesh vertices, float32 (float64 also accepted on CPU).
    faces : Int[torch.Tensor, "n_faces 3"]
        Triangle vertex indices, int32 or int64 (converted to int32).

    Returns
    -------
    SdfStructure
        The structure (a NamedTuple of tensors). ``flags`` holds the counts of
        out-of-range face indices, degenerate faces, boundary edges, and
        non-manifold edges. ``data`` holds the backend's tensors: they are
        opaque, do not index into them. It is empty when the native
        implementation built the structure.

    Notes
    -----
    No host synchronization on the backend. On CUDA an out-of-range face index
    raises through ``torch._assert_async`` at the next synchronization
    (outside ``torch.compile``); the CPU build raises immediately. Degenerate
    faces are accepted. Forward-only.
    """
    SDF_BUILD.validate(spec(vertices), spec(faces), casts=True)
    # Forward-only: a structure never carries autograd history, so a
    # differentiable vertex tensor upstream cannot make the query backward
    # reach a build node without a formula.
    vertices = vertices.detach().contiguous()
    faces = faces.detach().to(torch.int32).contiguous()
    if torch.compiler.is_compiling() or needs_dispatcher(vertices, faces):
        built = _sdf_build_op(vertices, faces)
    else:
        built = _build_run(vertices, faces)
    *data, flags = built
    return SdfStructure(vertices, faces, flags, tuple(data))


def sdf_query(
    structure: SdfStructure,
    points: Float[torch.Tensor, "... 3"],
    *,
    max_dist: float = math.inf,
    sign: str = "pseudo_normal",
    accuracy: float = DEFAULT_ACCURACY,
    threshold: float = DEFAULT_THRESHOLD,
    return_feature: bool = False,
) -> tuple[torch.Tensor, ...]:
    """
    Signed distance from points to the mesh behind ``structure``.

    Parameters
    ----------
    structure : SdfStructure
        Output of ``sdf_build``.
    points : Float[torch.Tensor, "... 3"]
        Query points, ``[..., 3]``; leading dimensions are kept. Converted to
        the structure's dtype.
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

    Returns
    -------
    sdf : Float[torch.Tensor, "..."]
        Signed distance (negative inside).
    closest : Float[torch.Tensor, "... 3"]
        Closest point on the mesh.
    face : Int[torch.Tensor, "..."]
        Original face index of the closest triangle, int64 (-1 on a miss).
    feature : Int[torch.Tensor, "..."]
        Only when ``return_feature``.

    Notes
    -----
    Differentiable w.r.t. ``points`` (``sdf`` and ``closest``): the gradient
    is analytic (unit vector to the closest point, feature projector for the
    closest point), zero on misses and exactly on the surface, and supports
    double backward. Ties resolve to the lowest-dimensional feature and then
    the lowest face id, so results are bitwise deterministic.
    """
    # The structure's tensors are passed on as they are, so their real layout is validated.
    described = describe_structure(structure, _layout_spec)
    SDF_QUERY.validate(described, spec(points), max_dist, sign, accuracy, threshold, casts=True)
    vertices, faces, flags, data = structure
    pts = points.to(vertices.dtype).reshape(-1, 3).contiguous()
    scalars = (float(max_dist), sign_mode_code(sign), float(accuracy), float(threshold))
    if torch.compiler.is_compiling() or needs_dispatcher(pts, vertices, faces, flags, *data):
        flat = _sdf_query_op(pts, vertices, faces, flags, data, *scalars)
    else:
        flat = sdf_query_impls(pts, structure, *scalars)
    shapes = SDF_QUERY.abstract_eval(tuple(points.shape), described.vertices.dtype)
    out = tuple(t.reshape(shape) for t, (shape, _) in zip(flat, shapes, strict=True))
    return out if return_feature else out[:3]


def signed_distance_field(
    vertices: Float[torch.Tensor, "n_vertices 3"],
    faces: Int[torch.Tensor, ...],
    points: Float[torch.Tensor, "... 3"],
    *,
    max_dist: float = math.inf,
    sign: str = "pseudo_normal",
    accuracy: float = DEFAULT_ACCURACY,
    threshold: float = DEFAULT_THRESHOLD,
) -> tuple[Float[torch.Tensor, ...], Float[torch.Tensor, "... 3"], Int[torch.Tensor, ...]]:
    """
    One-shot signed distance field: ``sdf_build`` followed by ``sdf_query``.

    Parameters
    ----------
    vertices : Float[torch.Tensor, "n_vertices 3"]
        Mesh vertices, ``[V, 3]``, of any float dtype. The field is computed in
        float32 (float64 for float64 vertices in host memory).
    faces : Int[torch.Tensor, "..."]
        Triangle vertex indices, ``[F, 3]`` or flat ``[3 F]``, int32 or int64.
    points : Float[torch.Tensor, "... 3"]
        Query points, ``[..., 3]``, of any float dtype; ``sdf`` and ``closest``
        are returned in it.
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

    Returns
    -------
    sdf : Float[torch.Tensor, "..."]
        Signed distance in ``points.dtype``.
    closest : Float[torch.Tensor, "... 3"]
        Closest point in ``points.dtype``.
    face : Int[torch.Tensor, "..."]
        Closest face index, int64.

    Notes
    -----
    Rebuilds the structure on every call; prefer ``sdf_build`` +
    ``sdf_query`` when the same mesh is queried more than once.
    """
    SIGNED_DISTANCE_FIELD.validate(
        spec(vertices), spec(faces), spec(points), max_dist, sign, accuracy, threshold
    )
    if faces.ndim == 1:
        faces = faces.reshape(-1, 3)
    compute_dtype = torch_dtype(field_dtype(spec(vertices)))
    structure = sdf_build(vertices.to(compute_dtype), faces)
    sdf, closest, face = sdf_query(
        structure,
        points.to(compute_dtype),
        max_dist=max_dist,
        sign=sign,
        accuracy=accuracy,
        threshold=threshold,
    )
    return sdf.to(points.dtype), closest.to(points.dtype), face


# The backend is asked at trace time; torch.compile bakes the answer into the graph.
# The mark is set on the function itself, so it also holds inside SDF_QUERY.validate.
_backend_built = torch.compiler.assume_constant_result(backend_built)


def _layout_spec(tensor: torch.Tensor) -> ArraySpec:
    """
    Describe a tensor the frontend passes on as it is, with its real layout.

    Parameters
    ----------
    tensor : torch.Tensor
        A structure tensor.

    Returns
    -------
    ArraySpec
        ``spec(tensor)``, carrying the strides of a non-contiguous tensor.
    """
    described = spec(tensor)
    if tensor.is_contiguous():
        return described
    return ArraySpec(described.shape, described.dtype, tuple(tensor.stride()), described.device_id)


def _query_alloc(
    points: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Allocate ``(sdf, closest, face, feature)`` for ``[Q, 3]`` points.

    Parameters
    ----------
    points : torch.Tensor
        ``[Q, 3]`` query points (device and float dtype of the outputs).

    Returns
    -------
    tuple of torch.Tensor
        Uninitialised ``sdf[Q]``, ``closest[Q, 3]``, ``face[Q]`` int64, ``feature[Q]`` int32.
    """
    sdf, closest, face, feature = (
        torch.empty(shape, dtype=torch_dtype(dt), device=points.device)
        for shape, dt in SDF_QUERY.abstract_eval(tuple(points.shape), dtype_code(points.dtype))
    )
    return sdf, closest, face, feature


# ---------------------------------------------------------- implementations

# Build and query share one PNO_IMPL key ("sdf"), so forcing one
# implementation forces both.
sdf_build_impls = Dispatch("sdf")


sdf_query_impls = Dispatch("sdf")


def _backend_queries(_points: object, structure: SdfStructure, *_scalars: object) -> bool:
    """
    Report whether the compiled backend serves a query of ``structure``.

    Parameters
    ----------
    _points : object
        The query points (unused).
    structure : SdfStructure
        The structure to query.
    *_scalars : object
        The query scalars (unused).

    Returns
    -------
    bool
        The backend is in use and built ``structure.data``. A structure built
        by the native implementation (``data == ()``) is left to the native
        query.
    """
    vertices, faces, _, data = structure
    built: bool = _backend_built(
        int(vertices.shape[0]),
        int(faces.shape[0]),
        dtype_code(vertices.dtype),
        tuple((tuple(int(n) for n in t.shape), dtype_code(t.dtype)) for t in data),
    )
    return built


@sdf_build_impls.register("backend", priority=30, supports=lambda *_: _backend.enabled())
def _backend_build(vertices: torch.Tensor, faces: torch.Tensor) -> list[torch.Tensor]:
    """
    Build the structure on the compiled backend (CUDA or CPU).

    Parameters
    ----------
    vertices : torch.Tensor
        ``[V, 3]`` contiguous.
    faces : torch.Tensor
        ``[F, 3]`` int32 contiguous.

    Returns
    -------
    list of torch.Tensor
        The backend's opaque tensors, then ``flags``.
    """
    v, f = vertices.shape[0], faces.shape[0]
    code = dtype_code(vertices.dtype)
    layout = SDF_BUILD.abstract_eval(v, f, code, backend=True)
    built = [
        torch.empty(shape, dtype=torch_dtype(dt), device=vertices.device) for shape, dt in layout
    ]
    ptrs = [t.data_ptr() for t in (vertices, faces, *built)]
    if not vertices.is_cuda:
        _C.sdf_build_cpu(ptrs, v, f, int(code))
        return built
    workspace_bytes = _C.sdf_build_workspace_size(v, f)
    workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device=vertices.device)
    _C.sdf_build(
        ptrs,
        v,
        f,
        int(code),
        workspace=workspace.data_ptr(),
        workspace_bytes=workspace_bytes,
        stream=torch.cuda.current_stream(vertices.device).cuda_stream,
        device=vertices.device.index,
    )
    return built


@sdf_build_impls.register(
    "triton",
    priority=20,
    supports=lambda vertices, _faces: (
        vertices.is_cuda and _triton.available() and vertices.dtype == torch.float32
    ),
    devices=("cuda",),
)
def _triton_build(vertices: torch.Tensor, faces: torch.Tensor) -> list[torch.Tensor]:
    """
    Build the structure for the Triton query path (delegates to ``_native_build``).

    Parameters
    ----------
    vertices : torch.Tensor
        Contiguous ``[V, 3]`` float32 CUDA vertices.
    faces : torch.Tensor
        Contiguous ``[F, 3]`` int32 CUDA faces.

    Returns
    -------
    list of torch.Tensor
        ``[flags]`` (empty backend data; the Triton query builds its own grid).
    """
    built: list[torch.Tensor] = _native_build(vertices, faces)
    return built


@sdf_build_impls.register("native", priority=10)
def _native_build(vertices: torch.Tensor, faces: torch.Tensor) -> list[torch.Tensor]:
    """
    Count the mesh defects with torch (``_sdf_native.py``).

    Parameters
    ----------
    vertices : torch.Tensor
        ``[V, 3]`` contiguous.
    faces : torch.Tensor
        ``[F, 3]`` int32 contiguous.

    Returns
    -------
    list of torch.Tensor
        ``flags`` alone: the native query needs nothing but the mesh.
    """
    return [_sdf_native.build(vertices, faces)]


@sdf_query_impls.register("backend", priority=30, supports=_backend_queries)
def _backend_query(
    points: torch.Tensor,
    structure: SdfStructure,
    max_dist: float,
    sign_mode: int,
    accuracy: float,
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Query a structure on the compiled backend (CUDA or CPU).

    Parameters
    ----------
    points : torch.Tensor
        ``[Q, 3]`` contiguous in the structure's dtype.
    structure : SdfStructure
        The structure (contiguous tensors on the points' device).
    max_dist : float
        Miss radius (``inf`` = unbounded).
    sign_mode : int
        Sign mode code.
    accuracy : float
        Winding-number accuracy.
    threshold : float
        Winding-number inside threshold.

    Returns
    -------
    tuple of torch.Tensor
        ``(sdf[Q], closest[Q, 3], face[Q] i64, feature[Q] i32)``.
    """
    out = _query_alloc(points)
    q = points.shape[0]
    if q == 0:
        return out
    vertices, faces, flags, data = structure
    args = (
        [t.data_ptr() for t in (vertices, faces, *data, flags)],
        vertices.shape[0],
        faces.shape[0],
        int(dtype_code(vertices.dtype)),
        points.data_ptr(),
        q,
        float(max_dist) if math.isfinite(max_dist) else -1.0,
        sign_mode,
        float(accuracy),
        float(threshold),
        *(t.data_ptr() for t in out),
    )
    if not points.is_cuda:
        _C.sdf_query_cpu(*args)
        return out
    workspace_bytes = _C.sdf_query_workspace_size(q)
    workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device=points.device)
    _C.sdf_query(
        *args,
        workspace.data_ptr() if workspace_bytes else 0,
        workspace_bytes,
        torch.cuda.current_stream(points.device).cuda_stream,
        points.device.index,
    )
    return out


def _triton_query_supports(
    points: torch.Tensor,
    structure: SdfStructure,
    max_dist: float,
    sign_mode: int,
    accuracy: float,
    threshold: float,
) -> bool:
    """
    Report whether the Triton grid SDF kernel can serve this query.

    Parameters
    ----------
    points : torch.Tensor
        ``[Q, 3]`` contiguous query points.
    structure : SdfStructure
        Mesh query structure.
    max_dist : float
        Miss radius (``inf`` = unbounded).
    sign_mode : int
        Sign mode code.
    accuracy : float
        Winding-number accuracy.
    threshold : float
        Winding-number inside threshold.

    Returns
    -------
    bool
        True on CUDA float32 when Triton is available and sign mode is not
        winding number.
    """
    from physicsnemo_ops.ops.sdf import SIGN_MODES

    return (
        _triton.available()
        and points.is_cuda
        and points.dtype == torch.float32
        and sign_mode != SIGN_MODES["winding_number"]
    )


@sdf_query_impls.register("triton", priority=20, supports=_triton_query_supports, devices=("cuda",))
def _triton_query(
    points: torch.Tensor,
    structure: SdfStructure,
    max_dist: float,
    sign_mode: int,
    accuracy: float,
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Grid-accelerated Triton SDF query on CUDA (float32, pseudo-normal / unsigned).

    Parameters
    ----------
    points : torch.Tensor
        ``[Q, 3]`` contiguous float32 CUDA query points.
    structure : SdfStructure
        Mesh query structure.
    max_dist : float
        Miss radius (``inf`` = unbounded).
    sign_mode : int
        Sign mode code.
    accuracy : float
        Winding-number accuracy (unused).
    threshold : float
        Winding-number inside threshold (unused).

    Returns
    -------
    tuple of torch.Tensor
        ``(sdf[Q], closest[Q, 3], face[Q] i64, feature[Q] i32)``.
    """
    if points.shape[0] == 0:
        return _query_alloc(points)
    from ._triton import sdf as triton_sdf

    return triton_sdf.query(points, structure.vertices, structure.faces, max_dist, sign_mode)


@sdf_query_impls.register("native", priority=10)
def _native_query(
    points: torch.Tensor,
    structure: SdfStructure,
    max_dist: float,
    sign_mode: int,
    accuracy: float,
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Brute-force query with torch (``_sdf_native.py``); reads only the mesh.

    Parameters
    ----------
    points : torch.Tensor
        ``[Q, 3]`` contiguous in the structure's dtype.
    structure : SdfStructure
        The structure (contiguous tensors on the points' device).
    max_dist : float
        Miss radius (``inf`` = unbounded).
    sign_mode : int
        Sign mode code.
    accuracy : float
        Winding-number accuracy.
    threshold : float
        Winding-number inside threshold.

    Returns
    -------
    tuple of torch.Tensor
        ``(sdf[Q], closest[Q, 3], face[Q] i64, feature[Q] i32)``.
    """
    if points.shape[0] == 0:
        return _query_alloc(points)
    return _sdf_native.query(
        points, structure.vertices, structure.faces, max_dist, sign_mode, threshold
    )


def _build_run(vertices: torch.Tensor, faces: torch.Tensor) -> list[torch.Tensor]:
    """
    Build with the selected implementation.

    Parameters
    ----------
    vertices : torch.Tensor
        ``[V, 3]`` contiguous.
    faces : torch.Tensor
        ``[F, 3]`` int32 contiguous.

    Returns
    -------
    list of torch.Tensor
        The implementation's opaque tensors (none for ``native``), then ``flags``.
    """
    built: list[torch.Tensor] = sdf_build_impls(vertices, faces)
    if vertices.is_cuda:
        # Device-side check (no host sync): an out-of-range face index surfaces
        # at the next synchronization. Lives here so it also runs under
        # torch.compile and inside vmap's per-mesh loop.
        torch._assert_async(built[-1][0] == 0, "sdf_build: face index out of range (see flags[0])")
    return built


# ------------------------------------------------------------------ custom ops


@torch.library.custom_op("physicsnemo_ops::sdf_build", mutates_args=(), device_types="cuda")
def _sdf_build_op(vertices: torch.Tensor, faces: torch.Tensor) -> list[torch.Tensor]:
    """
    Build the SDF query structure (CUDA custom operator).

    Parameters
    ----------
    vertices : torch.Tensor
        ``[V, 3]`` float32 contiguous.
    faces : torch.Tensor
        ``[F, 3]`` int32 contiguous.

    Returns
    -------
    list of torch.Tensor
        The implementation's opaque tensors (none for ``native``), then ``flags``.
    """
    return _build_run(vertices, faces)


@_sdf_build_op.register_kernel("cpu")
def _(vertices, faces):
    """CPU kernel for ``physicsnemo_ops::sdf_build``."""
    return _build_run(vertices, faces)


@_sdf_build_op.register_fake
def _(vertices, faces):
    """Fake-tensor shape inference rule for torch.compile."""
    layout = SDF_BUILD.abstract_eval(
        vertices.shape[0],
        faces.shape[0],
        dtype_code(vertices.dtype),
        backend=sdf_build_impls.select(vertices, faces).name == _backend.NAME,
    )
    return [vertices.new_empty(shape, dtype=torch_dtype(dt)) for shape, dt in layout]


@_sdf_build_op.register_vmap
def _(info, in_dims, vertices, faces):
    """Vmap rule: one build per batch element (structures do not batch)."""
    v_dim, f_dim = in_dims
    outs = []
    for b in range(info.batch_size):
        v = vertices if v_dim is None else vertices.select(v_dim, b)
        f = faces if f_dim is None else faces.select(f_dim, b)
        outs.append(_sdf_build_op(v.contiguous(), f.contiguous()))
    stacked = [torch.stack(tensors) for tensors in zip(*outs, strict=True)]
    return stacked, [0] * len(stacked)


@torch.library.custom_op("physicsnemo_ops::sdf_query", mutates_args=(), device_types="cuda")
def _sdf_query_op(
    points: torch.Tensor,
    vertices: torch.Tensor,
    faces: torch.Tensor,
    flags: torch.Tensor,
    data: Sequence[torch.Tensor],
    max_dist: float,
    sign_mode: int,
    accuracy: float,
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Query the SDF structure (CUDA custom operator).

    Parameters
    ----------
    points : torch.Tensor
        ``[Q, 3]`` contiguous in the structure's dtype.
    vertices, faces, flags : torch.Tensor
        The structure's mesh and flags.
    data : sequence of torch.Tensor
        The structure's opaque tensors.
    max_dist : float
        Miss radius (``inf`` = unbounded).
    sign_mode : int
        Sign mode code.
    accuracy : float
        Winding-number accuracy.
    threshold : float
        Winding-number inside threshold.

    Returns
    -------
    tuple of torch.Tensor
        ``(sdf[Q], closest[Q, 3], face[Q] i64, feature[Q] i32)``.
    """
    structure = SdfStructure(vertices, faces, flags, tuple(data))
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] = sdf_query_impls(
        points, structure, max_dist, sign_mode, accuracy, threshold
    )
    return out


@_sdf_query_op.register_kernel("cpu")
def _(points, vertices, faces, flags, data, max_dist, sign_mode, accuracy, threshold):
    """CPU kernel for ``physicsnemo_ops::sdf_query``."""
    structure = SdfStructure(vertices, faces, flags, tuple(data))
    return sdf_query_impls(points, structure, max_dist, sign_mode, accuracy, threshold)


@_sdf_query_op.register_fake
def _(points, *rest):
    """Fake-tensor shape inference rule for torch.compile."""
    sdf, closest, face, feature = (
        points.new_empty(shape, dtype=torch_dtype(dt))
        for shape, dt in SDF_QUERY.abstract_eval(tuple(points.shape), dtype_code(points.dtype))
    )
    return sdf, closest, face, feature


def _setup_context(ctx, inputs, output):
    """
    Save what the analytic backward needs.

    Parameters
    ----------
    ctx : object
        Autograd context.
    inputs : tuple
        The custom-op inputs (points first, then the structure and scalars).
    output : tuple of torch.Tensor
        ``(sdf, closest, face, feature)``.
    """
    points, vertices, faces = inputs[0], inputs[1], inputs[2]
    ctx.num_data = len(inputs[4])
    sdf, closest, face, feature = output
    ctx.save_for_backward(points, vertices, faces, sdf, closest, face, feature)


def _backward(ctx, g_sdf, g_closest, _g_face, _g_feature):
    """
    Analytic gradient w.r.t. the query points.

    Parameters
    ----------
    ctx : object
        Autograd context holding the saved tensors.
    g_sdf : torch.Tensor
        Cotangent of ``sdf``.
    g_closest : torch.Tensor
        Cotangent of ``closest``.
    _g_face : torch.Tensor
        Unused (integer output).
    _g_feature : torch.Tensor
        Unused (integer output).

    Returns
    -------
    tuple
        Gradient w.r.t. ``points`` followed by ``None`` for every other input.

    Notes
    -----
    ``d|q - c|/dq`` is the unit vector from the closest point; the closest
    point moves with ``q`` through the projector of its feature (face plane,
    edge line, or nothing for a vertex). The closest point is linearised as
    ``c0 + J (q - q0)`` so second derivatives match the piecewise geometry.
    """
    points, vertices, faces, sdf, closest, face, feature = ctx.saved_tensors
    # No gradient for the structure (three tensors and the data list) or the scalars.
    none_rest = (None, None, None, [None] * ctx.num_data, None, None, None, None)
    if g_sdf is None and g_closest is None:
        return (None, *none_rest)
    hit = feature >= 0
    tri = vertices[faces[face.clamp(min=0)].long()]  # [Q, 3, 3]
    ab = tri[:, 1] - tri[:, 0]
    ac = tri[:, 2] - tri[:, 0]
    n = torch.linalg.cross(ab, ac)
    n = n / n.norm(dim=-1, keepdim=True).clamp_min(torch.finfo(points.dtype).tiny)
    edge_k = (feature - FEATURE_EDGE0).clamp(0, 2)
    idx = torch.arange(points.shape[0], device=points.device)
    e = tri[idx, (edge_k + 1) % 3] - tri[idx, edge_k]
    e = e / e.norm(dim=-1, keepdim=True).clamp_min(torch.finfo(points.dtype).tiny)
    eye = torch.eye(3, dtype=points.dtype, device=points.device).expand(points.shape[0], 3, 3)
    j_face = eye - n[:, :, None] * n[:, None, :]
    j_edge = e[:, :, None] * e[:, None, :]
    is_face = (feature == FEATURE_FACE)[:, None, None]
    is_edge = ((feature >= FEATURE_EDGE0) & (feature < FEATURE_VERTEX0))[:, None, None]
    jac = torch.where(is_face, j_face, torch.where(is_edge, j_edge, torch.zeros_like(eye)))
    jac = torch.where(hit[:, None, None], jac, torch.zeros_like(eye))
    # `closest` is itself an output with a grad_fn; detach it so the explicit
    # linearisation below is the only way it depends on `points` (double backward).
    c = closest.detach() + torch.einsum("qij,qj->qi", jac, points - points.detach())
    diff = points - c
    r = diff.norm(dim=-1, keepdim=True)
    sgn = torch.sign(sdf.detach())[:, None]
    grad = torch.zeros_like(points)
    if g_sdf is not None:
        grad = grad + g_sdf[:, None] * sgn * diff / r.clamp_min(torch.finfo(points.dtype).tiny)
    if g_closest is not None:
        grad = grad + torch.einsum("qij,qi->qj", jac, g_closest)
    grad = torch.where(hit[:, None], grad, torch.zeros_like(grad))
    grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
    return (grad, *none_rest)


_sdf_query_op.register_autograd(_backward, setup_context=_setup_context)


@_sdf_query_op.register_vmap
def _(info, in_dims, points, vertices, faces, flags, data, *scalars):
    """Vmap rule: fold the mapped query dim into Q; structures do not batch."""
    p_dim, *structure_dims = in_dims[:5]
    if any(d is not None for d in torch.utils._pytree.tree_leaves(structure_dims)):
        raise NotImplementedError(
            "sdf_query: vmap over the mesh is not supported; loop over meshes"
        )
    if p_dim is None:
        out = _sdf_query_op(points, vertices, faces, flags, data, *scalars)
        return out, (None, None, None, None)
    p = points.movedim(p_dim, 0)
    shape = p.shape[:-1]
    out = _sdf_query_op(p.reshape(-1, 3).contiguous(), vertices, faces, flags, data, *scalars)
    return (
        out[0].reshape(shape),
        out[1].reshape(*shape, 3),
        out[2].reshape(shape),
        out[3].reshape(shape),
    ), (0, 0, 0, 0)
