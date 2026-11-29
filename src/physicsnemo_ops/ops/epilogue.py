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
Abstract ``epilogue`` op definition: the elementwise tail of a GEMM-like op.

    epilogue(y[..., C], bias=b[C] | None, activation, residual=r[..., C] | None,
             scale: float, out_dtype)
        -> out[..., C] in out_dtype

    out = (act(y * scale + bias) + residual).to(out_dtype)

Every term is optional.

Notes
-----
Semantics shared by all frontends:

* ``y`` and ``out_dtype`` are float16, bfloat16, float32 or float64; the last
  axis of ``y`` is the channel axis.
* ``bias`` is per channel and has ``y``'s dtype. ``residual`` has ``y``'s shape
  and the output dtype. All operands are on one device.
* Activations are those of ``fused_mlp`` (`resolve_activation`).
* A 16-bit ``y`` with a 16-bit ``out_dtype`` is rounded once, at the end.
* ``scale`` is one real number, a constant: it is not an array and has no
  gradient.
* Differentiable (any order) in ``y``, ``bias`` and ``residual``.
"""

from __future__ import annotations

from numbers import Real
from typing import Any

from physicsnemo_ops._core.array import ArraySpec, same_device
from physicsnemo_ops._core.dtypes import DType, dtype_name
from physicsnemo_ops._core.registry import OpDef, register

# Dtypes the backend computes in on the host; on CUDA it serves every data dtype.
_BACKEND_CPU_DTYPES = (DType.FLOAT32, DType.FLOAT64)


def backend_serves(y_dtype: Any, out_dtype: Any, cuda: bool) -> bool:
    """
    Report whether the backend computes an epilogue in these dtypes.

    Parameters
    ----------
    y_dtype : DType or Any
        Dtype of ``y``.
    out_dtype : DType or Any
        Output dtype.
    cuda : bool
        Whether the operands are on CUDA (else on the host).

    Returns
    -------
    bool
        False when the frontends should run their own math.
    """
    served = EPILOGUE.data_dtypes if cuda else _BACKEND_CPU_DTYPES
    return y_dtype in served and out_dtype in served


def _validate(
    y: ArraySpec,
    bias: ArraySpec | None,
    residual: ArraySpec | None,
    out_dtype: Any,
    scale: Any = None,
) -> None:
    """
    Validate epilogue arguments (shapes, dtypes, devices).

    Parameters
    ----------
    y : ArraySpec
        Input ``(..., C)``.
    bias : ArraySpec or None
        Per-channel bias ``(C,)``, ``y``'s dtype.
    residual : ArraySpec or None
        Residual, ``y``'s shape, dtype ``out_dtype``.
    out_dtype : DType or Any
        Output dtype (a framework dtype without a `DType` code is rejected).
    scale : float or None, optional
        The multiplier: one real number for every element.

    Raises
    ------
    TypeError
        On non-floating dtypes, a bias / residual of the wrong dtype, or a
        ``scale`` that is not a real number.
    ValueError
        On shape or device mismatches.
    """
    if y.dtype not in EPILOGUE.data_dtypes or out_dtype not in EPILOGUE.data_dtypes:
        raise TypeError(
            f"epilogue: floating y and out_dtype required, got {dtype_name(y.dtype)}, {dtype_name(out_dtype)}"
        )
    if scale is not None and (isinstance(scale, bool) or not isinstance(scale, Real)):
        raise TypeError("epilogue: scale must be one real number, not an array")
    if y.ndim < 1:
        raise ValueError("epilogue: y must have at least one dimension")
    if bias is not None:
        if tuple(bias.shape) != (y.shape[-1],) or not same_device(bias, y):
            raise ValueError(f"epilogue: bias must be [{y.shape[-1]}] on y's device")
        if bias.dtype != y.dtype:
            raise TypeError(
                f"epilogue: bias dtype {dtype_name(bias.dtype)} != y dtype {dtype_name(y.dtype)}"
            )
    if residual is not None:
        if tuple(residual.shape) != tuple(y.shape) or not same_device(residual, y):
            raise ValueError("epilogue: residual must have y's shape and device")
        if residual.dtype != out_dtype:
            raise TypeError(
                f"epilogue: residual dtype {dtype_name(residual.dtype)} != out_dtype {dtype_name(out_dtype)}"
            )


def _abstract_eval(y_shape: tuple[int, ...], out_dtype: DType) -> tuple[tuple[int, ...], DType]:
    """
    Compute the output shape and dtype.

    Parameters
    ----------
    y_shape : tuple of int
        Input shape ``(..., C)``.
    out_dtype : DType
        Output dtype.

    Returns
    -------
    tuple
        ``(y_shape, out_dtype)``.
    """
    return tuple(y_shape), out_dtype


EPILOGUE = register(
    OpDef(
        name="epilogue",
        data_dtypes=(DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32, DType.FLOAT64),
        index_dtypes=(),
        abstract_eval=_abstract_eval,
        validate=_validate,
        workspace_bytes=None,
        notes=__doc__ or "",
    )
)
