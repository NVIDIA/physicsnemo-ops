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
Abstract ``layer_norm`` / ``rms_norm`` op definitions: normalization over the last axis.

    layer_norm(x[*B, C], weight[C]?, bias[C]?, residual[*B, C]?, eps)
        -> out[*B, C], h[*B, C], mean[*B], rstd[*B]
    rms_norm(x[*B, C], weight[C]?, residual[*B, C]?, eps)
        -> out[*B, C], h[*B, C], mean[*B], rstd[*B]

Notes
-----
Semantics shared by all frontends:

* An optional residual is added first: ``h = x + residual``. Layer norm is
  ``out = (h - mean(h)) * rstd * weight + bias`` with
  ``rstd = 1 / sqrt(var(h) + eps)`` (biased variance); RMS norm is
  ``out = h * rstd * weight`` with ``rstd = 1 / sqrt(mean(h^2) + eps)`` and
  takes no bias.
* ``x`` is floating point with a non-empty last axis; any leading dims are
  independent rows. ``weight`` / ``bias`` are ``[C]`` and ``residual`` has
  x's shape; all share x's dtype.
* ``h``, ``mean`` and ``rstd`` are what an implementation hands to the
  backward pass: ``h`` is empty without a residual (it is then ``x``), and
  the statistics are float64 for float64 data, else float32. Public
  frontends return ``out``, plus ``h`` on request.
* Differentiable in every array argument.
"""

from __future__ import annotations

from physicsnemo_ops._core.array import ArraySpec
from physicsnemo_ops._core.dtypes import DType, dtype_name
from physicsnemo_ops._core.registry import OpDef, register

_DATA_DTYPES = (DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32, DType.FLOAT64)


def stat_dtype(dtype: DType) -> DType:
    """
    Return the dtype of the per-row statistics for a data dtype.

    Parameters
    ----------
    dtype : DType
        Data dtype.

    Returns
    -------
    DType
        ``FLOAT64`` for float64 data, else ``FLOAT32``.
    """
    return DType.FLOAT64 if dtype == DType.FLOAT64 else DType.FLOAT32


def _check(
    name: str,
    x: ArraySpec,
    weight: ArraySpec | None,
    bias: ArraySpec | None,
    residual: ArraySpec | None,
) -> None:
    """
    Validate the arrays of one normalization call.

    Parameters
    ----------
    name : str
        Op name used to prefix error messages.
    x : ArraySpec
        Input, shape ``(*batch, C)``.
    weight, bias : ArraySpec or None
        Affine parameters, shape ``(C,)``.
    residual : ArraySpec or None
        Term added to x first, x's shape.

    Raises
    ------
    TypeError
        If x is not floating point or a term's dtype differs from x's.
    ValueError
        If x has an empty last axis or a term's shape is wrong.
    """
    if x.dtype not in _DATA_DTYPES:
        raise TypeError(f"{name}: floating x required, got {dtype_name(x.dtype)}")
    if x.ndim < 1 or x.shape[-1] == 0:
        raise ValueError(f"{name}: x needs a non-empty last axis")
    x_shape = tuple(x.shape)
    for label, term, shape in (
        ("weight", weight, x_shape[-1:]),
        ("bias", bias, x_shape[-1:]),
        ("residual", residual, x_shape),
    ):
        if term is None:
            continue
        if tuple(term.shape) != shape:
            raise ValueError(f"{name}: {label} must have shape {shape}")
        if term.dtype != x.dtype:
            raise TypeError(
                f"{name}: {label} dtype {dtype_name(term.dtype)} != x dtype {dtype_name(x.dtype)}"
            )


def _layer_norm_validate(
    x: ArraySpec,
    weight: ArraySpec | None = None,
    bias: ArraySpec | None = None,
    residual: ArraySpec | None = None,
) -> None:
    """
    Validate ``layer_norm`` arguments.

    Parameters
    ----------
    x : ArraySpec
        Input, shape ``(*batch, C)``, floating point.
    weight, bias : ArraySpec or None, optional
        Affine parameters, shape ``(C,)``, x's dtype.
    residual : ArraySpec or None, optional
        Term added to x first, x's shape and dtype.

    Raises
    ------
    TypeError
        If x is not floating point or a term's dtype differs from x's.
    ValueError
        If x has an empty last axis or a term's shape is wrong.
    """
    _check("layer_norm", x, weight, bias, residual)


def _rms_norm_validate(
    x: ArraySpec,
    weight: ArraySpec | None = None,
    bias: None = None,
    residual: ArraySpec | None = None,
) -> None:
    """
    Validate ``rms_norm`` arguments.

    The argument order matches ``layer_norm``; the bias slot must stay empty.

    Parameters
    ----------
    x : ArraySpec
        Input, shape ``(*batch, C)``, floating point.
    weight : ArraySpec or None, optional
        Scale, shape ``(C,)``, x's dtype.
    bias : None, optional
        Must be ``None``: RMS norm takes no bias.
    residual : ArraySpec or None, optional
        Term added to x first, x's shape and dtype.

    Raises
    ------
    TypeError
        If x is not floating point or a term's dtype differs from x's.
    ValueError
        If a bias is given, x has an empty last axis, or a term's shape is
        wrong.
    """
    if bias is not None:
        raise ValueError("rms_norm: takes no bias")
    _check("rms_norm", x, weight, None, residual)


def _abstract_eval(
    x_shape: tuple[int, ...], x_dtype: DType, has_residual: bool = False
) -> tuple[tuple[tuple[int, ...], DType], ...]:
    """
    Compute ``layer_norm`` / ``rms_norm`` output shapes and dtypes.

    Parameters
    ----------
    x_shape : tuple of int
        Shape of ``x``, ``(*batch, C)``.
    x_dtype : DType
        Element dtype of ``x``.
    has_residual : bool, optional
        Whether a residual is added to x.

    Returns
    -------
    tuple
        ``((out_shape, dtype), (h_shape, dtype), (mean_shape, stat),
        (rstd_shape, stat))``: ``out`` has x's shape, ``h`` has x's shape
        with a residual and is empty (``(0,)``) without one, and the
        statistics have shape ``(*batch,)`` and dtype ``stat_dtype(x_dtype)``.
    """
    x_shape = tuple(x_shape)
    rows = x_shape[:-1]
    stat = stat_dtype(x_dtype)
    h_shape = x_shape if has_residual else (0,)
    return (x_shape, x_dtype), (h_shape, x_dtype), (rows, stat), (rows, stat)


LAYER_NORM = register(
    OpDef(
        name="layer_norm",
        data_dtypes=_DATA_DTYPES,
        index_dtypes=(),
        abstract_eval=_abstract_eval,
        validate=_layer_norm_validate,
        notes=__doc__ or "",
    )
)

RMS_NORM = register(
    OpDef(
        name="rms_norm",
        data_dtypes=_DATA_DTYPES,
        index_dtypes=(),
        abstract_eval=_abstract_eval,
        validate=_rms_norm_validate,
        notes=__doc__ or "",
    )
)
