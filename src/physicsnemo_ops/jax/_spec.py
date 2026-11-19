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
Describe JAX arrays to the op definitions (``physicsnemo_ops.ops``).

``spec(a)`` is the only way the JAX frontend hands an array to an ``OpDef``:
shape and dtype, no data. It works on tracers.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from physicsnemo_ops._core.array import ArraySpec
from physicsnemo_ops._core.dtypes import DType

_DTYPES = {
    jnp.dtype("float16"): DType.FLOAT16,
    jnp.dtype("bfloat16"): DType.BFLOAT16,
    jnp.dtype("float32"): DType.FLOAT32,
    jnp.dtype("float64"): DType.FLOAT64,
    jnp.dtype("int32"): DType.INT32,
    jnp.dtype("int64"): DType.INT64,
}

_JAX_DTYPES = {code: dtype for dtype, code in _DTYPES.items()}


def jax_dtype(code: DType) -> Any:
    """
    Map a `DType` to the JAX / NumPy dtype.

    Parameters
    ----------
    code : DType
        A dtype code, e.g. from an ``OpDef.abstract_eval`` result.

    Returns
    -------
    numpy.dtype
        The dtype.
    """
    return _JAX_DTYPES[code]


def dtype_code(dtype: Any) -> Any:
    """
    Map a JAX / NumPy dtype to its `DType`.

    Parameters
    ----------
    dtype : Any
        Anything ``jnp.dtype`` accepts.

    Returns
    -------
    DType or numpy.dtype
        The code, or the dtype itself when it has none (definitions then
        reject it by name).
    """
    dtype = jnp.dtype(dtype)
    return _DTYPES.get(dtype, dtype)


def spec(a: Any) -> ArraySpec:
    """
    Describe an array to an op definition.

    Parameters
    ----------
    a : jax.Array
        Any array or tracer.

    Returns
    -------
    ArraySpec
        Shape and dtype. JAX arrays are always contiguous, and placement is
        not visible on tracers, so the device is reported as unknown.
    """
    return ArraySpec(tuple(a.shape), dtype_code(a.dtype))
