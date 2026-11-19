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
Dtype codes shared with the compiled backend.

`DType` matches the backend's dtype codes.
"""

from enum import IntEnum
from numbers import Integral


class DType(IntEnum):
    """Element dtype codes shared with the backend."""

    FLOAT16 = 0
    BFLOAT16 = 1
    FLOAT32 = 2
    FLOAT64 = 3
    INT32 = 4
    INT64 = 5


_ITEMSIZE = {
    DType.FLOAT16: 2,
    DType.BFLOAT16: 2,
    DType.FLOAT32: 4,
    DType.FLOAT64: 8,
    DType.INT32: 4,
    DType.INT64: 8,
}

# __cuda_array_interface__ typestrs. bfloat16 has no standard typestr and no
# CAI representation; it only arrives via the DLPack path.
_TYPESTR_TO_DTYPE = {
    "<f2": DType.FLOAT16,
    "<f4": DType.FLOAT32,
    "<f8": DType.FLOAT64,
    "<i4": DType.INT32,
    "<i8": DType.INT64,
}

_DTYPE_TO_TYPESTR = {v: k for k, v in _TYPESTR_TO_DTYPE.items()}


def itemsize(dtype: DType) -> int:
    """
    Return the size in bytes of one element of ``dtype``.

    Parameters
    ----------
    dtype : DType
        Dtype code to look up.

    Returns
    -------
    int
        Element size in bytes.
    """
    return _ITEMSIZE[dtype]


def from_typestr(typestr: str) -> DType:
    """
    Map a ``__cuda_array_interface__`` typestr to a `DType`.

    Parameters
    ----------
    typestr : str
        Array-interface typestr such as ``"<f4"``. ``"="``- and ``"|"``-style
        byte orders are normalized to little-endian, the only byte order
        supported on GPU.

    Returns
    -------
    DType
        The matching dtype code.

    Raises
    ------
    TypeError
        If the typestr maps to no supported dtype. bfloat16 has no standard
        typestr and no CAI representation; it only arrives via the DLPack
        path.
    """
    # "=f4" / "|i1"-style byte orders: only little-endian is supported on GPU.
    normalized = "<" + typestr[1:] if typestr[0] in "=|" else typestr
    try:
        return _TYPESTR_TO_DTYPE[normalized]
    except KeyError:
        raise TypeError(
            f"unsupported dtype typestr {typestr!r}; supported: "
            f"{sorted(_TYPESTR_TO_DTYPE)} (bfloat16 is DLPack-only)"
        ) from None


def np_typestr(dtype: DType) -> str:
    """
    Return the NumPy-style typestr for ``dtype``, used for allocation.

    Parameters
    ----------
    dtype : DType
        Dtype code to convert.

    Returns
    -------
    str
        Little-endian NumPy typestr such as ``"<f4"``.

    Raises
    ------
    TypeError
        If ``dtype`` has no NumPy dtype (bfloat16 is DLPack-only).
    """
    try:
        return _DTYPE_TO_TYPESTR[dtype]
    except KeyError:
        raise TypeError(f"{dtype!r} has no numpy typestr (bfloat16?)") from None


def dtype_name(dtype: object) -> str:
    """
    Name a dtype in an error message.

    Parameters
    ----------
    dtype : DType or Any
        A dtype code, or a framework dtype that has no code.

    Returns
    -------
    str
        ``"float32"`` for a code; the framework's own name otherwise.
    """
    return dtype.name.lower() if isinstance(dtype, DType) else str(dtype)


def is_int(value: object) -> bool:
    """
    Report whether a value is an integer count an op definition accepts.

    Parameters
    ----------
    value : Any
        A Python or NumPy integer, or a symbolic integer from a tracer
        (``torch.SymInt``). ``bool`` is not a count.

    Returns
    -------
    bool
        Whether ``value`` can be used as an integer.
    """
    if isinstance(value, bool):
        return False
    return isinstance(value, Integral) or type(value).__name__ == "SymInt"
