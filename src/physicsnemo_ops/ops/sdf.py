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
Abstract ``sdf`` op definitions: signed distance to a triangle mesh.

    sdf_build(vertices[V, 3], faces[F, 3]) -> SdfStructure
    sdf_query(structure, points[..., 3], max_dist, sign, accuracy, threshold)
        -> sdf[...], closest[..., 3], face[...] i64, feature[...] i32
    signed_distance_field(vertices[V, 3], faces[F, 3] or [3 F], points[..., 3],
                          max_dist, sign, accuracy, threshold)
        -> sdf[...], closest[..., 3], face[...] i64

Notes
-----
Semantics shared by all frontends:

* The structure is a tuple of plain tensors: the mesh it was built from,
  ``flags`` (four counters, below) and ``data``. Build once, query any
  number of times. ``data`` holds the backend's tensors; they are opaque
  (do not index into them) and their shapes come from the backend
  (``backend_layout``). A structure built by the native implementation has
  ``data == ()``. The native query reads only the mesh, so it serves any
  structure; the backend query serves the structures the backend built.
* Sign convention: negative inside, positive outside, ``0`` exactly on the
  surface. ``sign="pseudo_normal"`` uses the angle-weighted pseudo-normal of
  the closest FEATURE (face / edge / vertex), exact for watertight,
  consistently oriented meshes including sharp concave edges.
  ``sign="winding_number"`` is inside iff the generalized winding number
  exceeds ``threshold`` (0.5); a higher ``accuracy`` (2.0) is more accurate.
  Robust for non-watertight meshes. ``sign="none"`` returns the unsigned
  distance.
* Miss: no triangle strictly closer than ``max_dist`` -> ``sdf = NaN``,
  ``closest = NaN``, ``face = -1``, ``feature = -1``. ``max_dist = inf``
  (default) never misses a finite point; a point with a NaN or inf
  coordinate always misses.
* Ties resolve to the lowest-dimensional feature, then the lowest face id.
  Results are bitwise deterministic across runs and query orders.
* Degenerate faces (collapsed, collinear, repeated vertices) are never
  skipped: their closest point is on the spanning segment / point and they
  contribute nothing to pseudo-normals or winding numbers. Out-of-range face
  indices are clamped and counted into ``flags[0]``; the torch frontend also
  raises (at once on the CPU, at the next synchronization on CUDA). ``flags[1]`` counts degenerate faces; ``flags[2]`` / ``flags[3]``
  count boundary / non-manifold edges, where the pseudo-normal sign is
  unreliable (use ``winding_number``).
* Feature codes: 0 face interior, 1..3 edge ``k`` (between local vertices
  ``k`` and ``k + 1``), 4..6 vertex ``k``, -1 miss.
* Gradient: w.r.t. ``points`` only (analytic; see the torch frontend).
* Dtypes: the structure is float32, or float64 in host memory, with int32
  ``faces``. Frontends take int32 or int64 ``faces`` and ``points`` of any
  float dtype and convert them (``casts=True``); the generic CUDA frontend
  can only do so for arrays that have ``astype``.
* ``signed_distance_field`` is ``sdf_build`` followed by ``sdf_query``. It
  computes in float64 for float64 vertices in host memory and in float32
  otherwise, and returns ``sdf`` and ``closest`` in the dtype of ``points``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

from physicsnemo_ops import _backend
from physicsnemo_ops._core.array import CPU_DEVICE, ArraySpec, same_device
from physicsnemo_ops._core.dtypes import DType, dtype_name
from physicsnemo_ops._core.registry import OpDef, register

SIGN_MODES: dict[str, int] = {"none": 0, "pseudo_normal": 1, "winding_number": 2}
DEFAULT_ACCURACY = 2.0
DEFAULT_THRESHOLD = 0.5

FEATURE_FACE = 0
FEATURE_EDGE0 = 1
FEATURE_VERTEX0 = 4
FEATURE_MISS = -1

NUM_FLAGS = 4
#: A face is degenerate (a segment or a point) when its height is below this
#: fraction of its longest edge.
DEGENERATE_REL_HEIGHT = 1e-7
_FLOATING = (DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32, DType.FLOAT64)
# What the native build returns: the flags only.
NATIVE_LAYOUT: tuple[tuple[tuple[int, ...], DType], ...] = (((NUM_FLAGS,), DType.INT32),)


class SdfStructure(NamedTuple):
    """
    Query structure of one triangle mesh (plain tensors).

    Every frontend uses this same tuple type, so it is a pytree for torch and
    JAX.

    Attributes
    ----------
    vertices : array
        ``[V, 3]`` mesh vertices the structure was built from.
    faces : array
        ``[F, 3]`` int32 triangle vertex indices.
    flags : array
        ``[4]`` int32 counters: out-of-range face indices, degenerate faces,
        boundary edges, non-manifold edges.
    data : tuple of array
        The backend's tensors. Opaque: do not index into them. Empty for a
        structure built by the native implementation.
    """

    vertices: Any
    faces: Any
    flags: Any
    data: tuple[Any, ...] = ()

    @property
    def num_vertices(self) -> int:
        """
        Number of mesh vertices.

        Returns
        -------
        int
            ``V``.
        """
        return int(self.vertices.shape[0])

    @property
    def num_faces(self) -> int:
        """
        Number of mesh faces.

        Returns
        -------
        int
            ``F``.
        """
        return int(self.faces.shape[0])


def sign_mode_code(sign: str | int) -> int:
    """
    Map a sign-mode name to its integer code.

    Parameters
    ----------
    sign : str or int
        ``"none"``, ``"pseudo_normal"``, ``"winding_number"``, or a code.

    Returns
    -------
    int
        The integer code.

    Raises
    ------
    ValueError
        If the mode is unknown.
    """
    if isinstance(sign, int) and not isinstance(sign, bool) and sign in SIGN_MODES.values():
        return sign
    try:
        return SIGN_MODES[sign]  # type: ignore[index]
    except (KeyError, TypeError):
        raise ValueError(f"sdf: sign must be one of {sorted(SIGN_MODES)}, got {sign!r}") from None


def backend_layout(
    num_vertices: Any, num_faces: Any, dtype: DType
) -> tuple[tuple[tuple[int, ...], DType], ...]:
    """
    Ask the backend for the shapes and dtypes of the tensors its build fills.

    Parameters
    ----------
    num_vertices : int
        ``V`` (a symbolic int is specialised).
    num_faces : int
        ``F`` (a symbolic int is specialised).
    dtype : DType
        Float dtype of the vertices.

    Returns
    -------
    tuple
        ``(shape, dtype)`` per tensor: the ``data`` tensors in order, then
        ``flags``.
    """
    from physicsnemo_ops import _C

    layout = _C.sdf_structure_layout(int(num_vertices), int(num_faces), int(dtype))
    return tuple((tuple(shape), DType(code)) for shape, code in layout)


def backend_built(
    num_vertices: Any,
    num_faces: Any,
    dtype: DType,
    data: Sequence[tuple[tuple[Any, ...], DType | None]],
) -> bool:
    """
    Report whether ``data`` is what the backend in use builds for a mesh.

    Parameters
    ----------
    num_vertices : int
        ``V``.
    num_faces : int
        ``F``.
    dtype : DType
        Float dtype of the vertices.
    data : sequence of (shape, DType)
        Shape and dtype of every ``structure.data`` tensor.

    Returns
    -------
    bool
        False for empty ``data`` (a native-built structure) and without the
        backend.
    """
    if not data or not _backend.enabled():
        return False
    return tuple(data) == backend_layout(num_vertices, num_faces, dtype)[:-1]


def describe_structure(structure: Any, spec: Callable[[Any], Any]) -> SdfStructure:
    """
    Describe the arrays of a structure to the op definitions.

    Parameters
    ----------
    structure : SdfStructure
        A structure holding a frontend's arrays.
    spec : Callable
        The frontend's array description (``array -> ArraySpec``).

    Returns
    -------
    SdfStructure
        The same structure, holding the description of every array.

    Raises
    ------
    TypeError
        If ``structure`` is not an ``SdfStructure``.
    """
    _check_structure_type(structure)
    vertices, faces, flags, data = structure
    return SdfStructure(spec(vertices), spec(faces), spec(flags), tuple(spec(a) for a in data))


def field_dtype(vertices: ArraySpec) -> DType:
    """
    Float dtype ``signed_distance_field`` computes in.

    Parameters
    ----------
    vertices : ArraySpec
        The mesh vertices, any dtype.

    Returns
    -------
    DType
        ``FLOAT64`` for float64 vertices in host memory, else ``FLOAT32``.
    """
    if vertices.dtype == DType.FLOAT64 and vertices.device_id == CPU_DEVICE:
        return DType.FLOAT64
    return DType.FLOAT32


def _check_structure_type(structure: Any) -> None:
    """
    Reject anything that is not an ``SdfStructure``.

    Parameters
    ----------
    structure : Any
        Candidate structure.

    Raises
    ------
    TypeError
        If it is not an ``SdfStructure`` with a tuple of ``data``.
    """
    if not isinstance(structure, SdfStructure) or not isinstance(structure.data, tuple):
        raise TypeError("sdf_query: structure must be an SdfStructure from sdf_build")


def _check_mesh_dtypes(op: str, vertices: ArraySpec, faces: ArraySpec, casts: bool) -> None:
    """
    Check the dtypes of a mesh.

    Parameters
    ----------
    op : str
        Op name for the error messages.
    vertices : ArraySpec
        Mesh vertices.
    faces : ArraySpec
        Mesh faces.
    casts : bool
        Whether the frontend casts int64 ``faces`` to int32.

    Raises
    ------
    TypeError
        On unsupported dtypes.
    """
    if vertices.dtype not in (DType.FLOAT32, DType.FLOAT64):
        raise TypeError(
            f"{op}: vertices must be float32 or float64, got {dtype_name(vertices.dtype)}"
        )
    # Unknown placement (-1) is not known to be host memory.
    if vertices.dtype != DType.FLOAT32 and vertices.device_id != CPU_DEVICE:
        raise TypeError(f"{op}: CUDA structures are float32 only")
    if faces.dtype != DType.INT32 and not (casts and faces.dtype == DType.INT64):
        allowed = "int32 or int64" if casts else "int32"
        raise TypeError(f"{op}: faces must be {allowed}, got {dtype_name(faces.dtype)}")


def _validate_build(vertices: ArraySpec, faces: ArraySpec, *, casts: bool = False) -> None:
    """
    Validate ``sdf_build`` arguments.

    Parameters
    ----------
    vertices : ArraySpec
        ``[V, 3]`` float32 (float64 allowed in host memory).
    faces : ArraySpec
        ``[F, 3]`` int32, on the device of ``vertices``.
    casts : bool, optional
        Whether the frontend casts ``faces`` to int32 itself; int64 ``faces``
        are then accepted too.

    Raises
    ------
    ValueError
        On bad shapes, layouts, mismatched devices, or an empty mesh.
    TypeError
        On unsupported dtypes.
    """
    _check_mesh_dtypes("sdf_build", vertices, faces, casts)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("sdf_build: expected vertices [V, 3] and faces [F, 3]")
    if faces.shape[0] < 1 or vertices.shape[0] < 1:
        raise ValueError("sdf_build: mesh must have at least one face and one vertex")
    if not same_device(vertices, faces):
        raise ValueError("sdf_build: vertices and faces must be on the same device")
    if not vertices.is_c_contiguous() or not faces.is_c_contiguous():
        raise ValueError("sdf_build: inputs must be C-contiguous")


def _validate_query(
    structure: SdfStructure,
    points: ArraySpec,
    max_dist: float = math.inf,
    sign: str | int = "pseudo_normal",
    accuracy: float = DEFAULT_ACCURACY,
    threshold: float = DEFAULT_THRESHOLD,
    *,
    casts: bool = False,
) -> None:
    """
    Validate ``sdf_query`` arguments.

    Parameters
    ----------
    structure : SdfStructure
        The structure, as descriptions of its arrays (`describe_structure`).
    points : ArraySpec
        ``[..., 3]`` in the structure's float dtype, on its device.
    max_dist : float, optional
        Non-negative (``inf`` = unbounded).
    sign : str or int, optional
        Sign mode.
    accuracy : float, optional
        Positive winding-number accuracy.
    threshold : float, optional
        Winding-number inside threshold in ``(0, 1)``.
    casts : bool, optional
        Whether the frontend casts ``points`` to the structure's dtype itself;
        ``points`` of any dtype are then accepted.

    Raises
    ------
    ValueError
        On bad shapes, layouts, mismatched devices, or parameter ranges.
    TypeError
        On a wrong structure type or dtype mismatches.
    """
    _check_structure_type(structure)
    vertices, faces, flags, data = structure
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("sdf_query: structure has invalid vertices/faces")
    _check_mesh_dtypes("sdf_query", vertices, faces, False)
    if tuple(flags.shape) != (NUM_FLAGS,) or flags.dtype != DType.INT32:
        raise ValueError("sdf_query: structure flags must be int32 [4]")
    if not same_device(vertices, faces, flags, *data):
        raise ValueError("sdf_query: a structure tensor is on another device")
    if not all(view.is_c_contiguous() for view in (vertices, faces, flags, *data)):
        raise ValueError("sdf_query: structure tensors must be C-contiguous")
    specs = tuple((tuple(view.shape), view.dtype) for view in data)
    if (
        specs
        and _backend.enabled()
        and not backend_built(vertices.shape[0], faces.shape[0], vertices.dtype, specs)
    ):
        raise ValueError("sdf_query: structure data does not match the backend's layout")
    if points.ndim < 1 or points.shape[-1] != 3:
        raise ValueError("sdf_query: expected points [..., 3]")
    if not same_device(vertices, points):
        raise ValueError("sdf_query: points must be on the structure's device")
    if not casts and points.dtype != vertices.dtype:
        raise TypeError("sdf_query: points must have the structure's float dtype")
    if not points.is_c_contiguous():
        raise ValueError("sdf_query: points must be C-contiguous")
    check_query_scalars(max_dist, accuracy, threshold)
    sign_mode_code(sign)


def _validate_field(
    vertices: ArraySpec,
    faces: ArraySpec,
    points: ArraySpec,
    max_dist: float = math.inf,
    sign: str | int = "pseudo_normal",
    accuracy: float = DEFAULT_ACCURACY,
    threshold: float = DEFAULT_THRESHOLD,
) -> None:
    """
    Validate ``signed_distance_field`` arguments.

    Parameters
    ----------
    vertices : ArraySpec
        ``[V, 3]`` of any dtype (computed in `field_dtype`).
    faces : ArraySpec
        ``[F, 3]`` or flat ``[3 F]``, int32 or int64.
    points : ArraySpec
        ``[..., 3]`` of any floating-point dtype.
    max_dist : float, optional
        Non-negative (``inf`` = unbounded).
    sign : str or int, optional
        Sign mode.
    accuracy : float, optional
        Positive winding-number accuracy.
    threshold : float, optional
        Winding-number inside threshold in ``(0, 1)``.

    Raises
    ------
    ValueError
        On bad shapes, mismatched devices, an empty mesh, or parameter ranges.
    TypeError
        On unsupported dtypes.
    """
    if faces.ndim == 1:
        if faces.shape[0] % 3 != 0:
            raise ValueError("signed_distance_field: flat faces must have 3 * F entries")
        faces = ArraySpec((faces.shape[0] // 3, 3), faces.dtype, None, faces.device_id)
    if points.dtype not in _FLOATING:
        raise TypeError("signed_distance_field: points must be floating point")
    # The mesh as the frontend hands it to sdf_build.
    vertices = ArraySpec(vertices.shape, field_dtype(vertices), None, vertices.device_id)
    _validate_build(vertices, faces, casts=True)
    # What sdf_build returns for this mesh, as far as the query contract goes.
    flags = ArraySpec((NUM_FLAGS,), DType.INT32, None, vertices.device_id)
    faces = ArraySpec(faces.shape, DType.INT32, None, faces.device_id)
    structure = SdfStructure(vertices, faces, flags)
    _validate_query(structure, points, max_dist, sign, accuracy, threshold, casts=True)


def check_query_scalars(max_dist: Any, accuracy: Any, threshold: Any) -> tuple[float, float, float]:
    """
    Coerce and range-check the query scalars.

    Parameters
    ----------
    max_dist : real scalar
        Miss radius; non-negative, ``inf`` for unbounded, NaN rejected.
    accuracy : real scalar
        Winding-number accuracy; finite and positive.
    threshold : real scalar
        Winding-number inside threshold; strictly inside ``(0, 1)``.

    Returns
    -------
    tuple of float
        ``(max_dist, accuracy, threshold)`` as Python floats.

    Raises
    ------
    ValueError
        On a non-real (or bool) scalar or an out-of-range value.
    """
    try:
        if any(isinstance(x, bool) for x in (max_dist, accuracy, threshold)):
            raise TypeError
        md, acc, thr = float(max_dist), float(accuracy), float(threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "sdf_query: max_dist, accuracy and threshold must be real scalars"
        ) from exc
    # Comparisons, not math.isnan/isinf: under torch.compile the scalars may be
    # symbolic floats, which compare (and guard) but do not convert.
    if md != md or md < 0:  # noqa: PLR0124 (NaN test)
        raise ValueError("sdf_query: max_dist must be a non-negative float")
    if not acc > 0 or acc == math.inf:
        raise ValueError("sdf_query: accuracy must be positive")
    if not 0 < thr < 1:
        raise ValueError("sdf_query: threshold must be in (0, 1)")
    return md, acc, thr


def _abstract_eval_build(
    num_vertices: Any, num_faces: Any, dtype: DType, backend: bool | None = None
) -> tuple[tuple[tuple[Any, ...], DType], ...]:
    """
    Output shapes and dtypes of ``sdf_build``.

    Parameters
    ----------
    num_vertices : int
        ``V``.
    num_faces : int
        ``F``.
    dtype : DType
        Float dtype of the vertices.
    backend : bool, optional
        Whether the backend builds the structure. Defaults to whether the
        backend is in use.

    Returns
    -------
    tuple
        ``(shape, dtype)`` per built tensor, ``flags`` last: the backend's
        layout when it builds, else the flags only.
    """
    if _backend.enabled() if backend is None else backend:
        return backend_layout(num_vertices, num_faces, dtype)
    return NATIVE_LAYOUT


def _abstract_eval_query(
    points_shape: tuple[Any, ...], dtype: DType
) -> tuple[tuple[tuple[Any, ...], DType], ...]:
    """
    Output shapes and dtypes of ``sdf_query``.

    Parameters
    ----------
    points_shape : tuple of int
        ``(*lead, 3)``.
    dtype : DType
        Float dtype of the structure.

    Returns
    -------
    tuple
        ``((*lead,), dtype), ((*lead, 3), dtype), ((*lead,), INT64), ((*lead,), INT32)``:
        ``sdf``, ``closest``, ``face`` and ``feature``.
    """
    lead = tuple(points_shape[:-1])
    return (lead, dtype), ((*lead, 3), dtype), (lead, DType.INT64), (lead, DType.INT32)


def _abstract_eval_field(
    points_shape: tuple[Any, ...], dtype: Any
) -> tuple[tuple[tuple[Any, ...], Any], ...]:
    """
    Output shapes and dtypes of ``signed_distance_field``.

    Parameters
    ----------
    points_shape : tuple of int
        ``(*lead, 3)``.
    dtype : DType
        Dtype of ``points``.

    Returns
    -------
    tuple
        ``((*lead,), dtype), ((*lead, 3), dtype), ((*lead,), INT64)``: ``sdf``,
        ``closest`` and ``face``.
    """
    return _abstract_eval_query(points_shape, dtype)[:3]


def _workspace_bytes_build(num_vertices: int, num_faces: int) -> int:
    """
    Workspace bytes for ``sdf_build``.

    Parameters
    ----------
    num_vertices : int
        ``V``.
    num_faces : int
        ``F``.

    Returns
    -------
    int
        Bytes (a pure function of the shape).
    """
    from physicsnemo_ops import _C

    return int(_C.sdf_build_workspace_size(num_vertices, num_faces))


def _workspace_bytes_query(num_queries: int) -> int:
    """
    Workspace bytes for ``sdf_query``.

    Parameters
    ----------
    num_queries : int
        ``Q``.

    Returns
    -------
    int
        Bytes (a pure function of the shape).
    """
    from physicsnemo_ops import _C

    return int(_C.sdf_query_workspace_size(num_queries))


SDF_BUILD = register(
    OpDef(
        name="sdf_build",
        data_dtypes=(DType.FLOAT32, DType.FLOAT64),
        index_dtypes=(DType.INT32, DType.INT64),
        abstract_eval=_abstract_eval_build,
        validate=_validate_build,
        workspace_bytes=_workspace_bytes_build,
        notes=__doc__ or "",
    )
)

SDF_QUERY = register(
    OpDef(
        name="sdf_query",
        data_dtypes=(DType.FLOAT32, DType.FLOAT64),
        index_dtypes=(DType.INT32,),
        abstract_eval=_abstract_eval_query,
        validate=_validate_query,
        workspace_bytes=_workspace_bytes_query,
        notes=__doc__ or "",
    )
)

SIGNED_DISTANCE_FIELD = register(
    OpDef(
        name="signed_distance_field",
        data_dtypes=_FLOATING,
        index_dtypes=(DType.INT32, DType.INT64),
        abstract_eval=_abstract_eval_field,
        validate=_validate_field,
        notes=__doc__ or "",
    )
)
