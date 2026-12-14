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
Abstract ``farthest_point_sampling`` op definition: greedy farthest-point sampling.

    farthest_point_sampling(points[*B, N, D] f32, num_samples, start[*B] i32/i64 = None)
        -> indices[*B, num_samples] i32

Notes
-----
Semantics shared by all frontends:

* Greedy: the first sample is ``start`` (point 0 when ``start`` is ``None``);
  each next sample is the point whose squared distance to the nearest sample
  so far is largest. Ties go to the lowest index, so the result is
  deterministic.
* Squared distances are float32, summed over the axes in order.
* Any ``D >= 1`` and ``1 <= num_samples <= N``. Once every distinct point is
  taken, the remaining samples repeat point 0.
* Coordinates must be finite and ``start`` values must lie in ``[0, N)``.
  Neither is checked; out-of-contract values give an unspecified result.
* Leading batch dims are independent point clouds; indices are local to
  their cloud.
* Discrete and non-differentiable: forward-only in every frontend.
"""

from __future__ import annotations

from physicsnemo_ops._core.array import ArraySpec, same_device
from physicsnemo_ops._core.dtypes import DType, dtype_name
from physicsnemo_ops._core.registry import OpDef, register


def _validate(points: ArraySpec, num_samples: int, start: ArraySpec | None = None) -> None:
    """
    Validate farthest-point-sampling arguments.

    Parameters
    ----------
    points : ArraySpec
        Point clouds, shape ``(*batch, N, D)`` float32.
    num_samples : int
        Samples per cloud, ``1 <= num_samples <= N``.
    start : ArraySpec or None, optional
        Initial point index per cloud, shape ``(*batch,)`` int32 or int64,
        on the same device as ``points``.

    Raises
    ------
    TypeError
        If a dtype or ``num_samples``'s type is unsupported.
    ValueError
        If shapes, devices, contiguity, or ``num_samples``'s range are
        invalid.
    """
    name = "farthest_point_sampling"
    if points.ndim < 2 or points.shape[-1] < 1:
        raise ValueError(f"{name}: expected points [*batch, N, D] with D >= 1")
    if points.dtype != DType.FLOAT32:
        raise TypeError(f"{name}: points must be float32, got {dtype_name(points.dtype)}")
    if not isinstance(num_samples, int) or isinstance(num_samples, bool):
        raise TypeError(f"{name}: num_samples must be an int")
    if not 1 <= num_samples <= points.shape[-2]:
        raise ValueError(
            f"{name}: num_samples must be in [1, N], got {num_samples} for N = {points.shape[-2]}"
        )
    if not points.is_c_contiguous():
        raise ValueError(f"{name}: points must be C-contiguous")
    if start is not None:
        if tuple(start.shape) != tuple(points.shape[:-2]):
            raise ValueError(
                f"{name}: start must have batch shape {tuple(points.shape[:-2])}, "
                f"got {tuple(start.shape)}"
            )
        if start.dtype not in (DType.INT32, DType.INT64):
            raise TypeError(f"{name}: start must be int32 or int64, got {dtype_name(start.dtype)}")
        if not same_device(points, start):
            raise ValueError(f"{name}: points and start must be on the same device")
        if not start.is_c_contiguous():
            raise ValueError(f"{name}: start must be C-contiguous")


def _abstract_eval(
    points_shape: tuple[int, ...], num_samples: int
) -> tuple[tuple[int, ...], DType]:
    """
    Compute the farthest-point-sampling output shape and dtype.

    Parameters
    ----------
    points_shape : tuple of int
        Shape of ``points``, ``(*batch, N, D)``.
    num_samples : int
        Samples per cloud.

    Returns
    -------
    tuple
        ``((*batch, num_samples), INT32)``.
    """
    return (*points_shape[:-2], num_samples), DType.INT32


FARTHEST_POINT_SAMPLING = register(
    OpDef(
        name="farthest_point_sampling",
        data_dtypes=(DType.FLOAT32,),
        index_dtypes=(DType.INT32, DType.INT64),
        abstract_eval=_abstract_eval,
        validate=_validate,
        notes=__doc__ or "",
    )
)
