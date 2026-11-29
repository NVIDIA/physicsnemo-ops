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
Serve the generic (CuPy, ...) frontend from the torch implementations.

Without the compiled backend, a generic-frontend op hands its arrays to the
torch frontend zero-copy over DLPack, on the caller's stream, and returns the
results in the caller's framework. torch must be installed for this path; the
torch op's dispatch table then picks the implementation (Triton or native),
honouring ``PNO_IMPL``.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import Any

from physicsnemo_ops._backend import BackendUnavailable
from physicsnemo_ops._core import resolve_stream


def _to_caller(result: Any, exemplar: Any) -> Any:
    """
    Convert torch results back to the exemplar's framework (zero-copy).

    Parameters
    ----------
    result : Any
        A torch tensor, or a tuple of them.
    exemplar : Any
        An input array of the caller's framework.

    Returns
    -------
    Any
        The same structure, as arrays of the caller's framework (CuPy for CuPy
        inputs; torch tensors for torch inputs or unknown frameworks).
    """
    if isinstance(result, tuple):
        return tuple(_to_caller(r, exemplar) for r in result)
    provider = type(exemplar).__module__.partition(".")[0]
    if provider == "cupy":
        import cupy

        return cupy.from_dlpack(result)
    return result


def torch_dtype(dtype: Any) -> Any:
    """
    Map a NumPy-style dtype (or its name) to the torch dtype.

    Parameters
    ----------
    dtype : Any
        A dtype object, a scalar type such as ``cupy.float32``, or a name
        such as ``"bfloat16"``; None passes through.

    Returns
    -------
    torch.dtype or None
        The torch dtype of that name.
    """
    if dtype is None:
        return None
    import numpy as np

    import torch

    try:  # NumPy's reading of the spec: Python float is float64
        name = np.dtype(dtype).name
    except TypeError:  # a name NumPy does not know, such as bfloat16
        name = getattr(dtype, "name", None) or getattr(dtype, "__name__", None) or str(dtype)
    return getattr(torch, name.rpartition(".")[2])


def call(
    torch_fn: Callable[..., Any], arrays: tuple[Any, ...], *args: Any, stream: int | None
) -> Any:
    """
    Run ``torch_fn(*arrays_as_torch, *args)`` on the caller's stream.

    Parameters
    ----------
    torch_fn : Callable
        A ``physicsnemo_ops.torch`` op.
    arrays : tuple
        The op's array arguments (None entries pass through).
    *args : Any
        The op's other positional arguments.
    stream : int or None
        Raw cudaStream_t to run on; defaults to the caller's current stream.

    Returns
    -------
    Any
        The op's results, in the framework of the first array.

    Raises
    ------
    BackendUnavailable
        If torch is not installed (the generic frontend then has no
        implementation without the backend).
    """
    try:
        import torch
    except ImportError:
        raise BackendUnavailable(
            "physicsnemo_ops.cuda: without the compiled backend this op runs through "
            "PyTorch, which is not installed"
        ) from None
    launch = stream if stream is not None else resolve_stream(arrays[0])
    # torch is Any when its stubs are absent and partly untyped otherwise.
    cuda: Any = torch.cuda
    from_dlpack: Any = getattr(torch, "from_dlpack")  # noqa: B009
    context = cuda.stream(cuda.ExternalStream(launch)) if launch else contextlib.nullcontext()
    with context:
        # Inside the stream context, so the producers order their data for it.
        tensors = [None if a is None else from_dlpack(a) for a in arrays]
        result = torch_fn(*tensors, *args)
    return _to_caller(result, arrays[0])


def call_op(name: str, *args: Any, stream: int | None, **kwargs: Any) -> Any:
    """
    Run ``physicsnemo_ops.torch.<name>`` with a generic-frontend call's arguments.

    Parameters
    ----------
    name : str
        The op's name; the torch frontend has the same signature.
    *args : Any
        The call's positional arguments. Arrays, and named tuples of arrays
        (an ``IndexPlan``), become torch tensors; the rest pass through.
    stream : int or None
        Raw cudaStream_t to run on; defaults to the caller's current stream.
    **kwargs : Any
        The call's options, converted the same way.

    Returns
    -------
    Any
        The op's results, in the framework of the first argument.

    Raises
    ------
    BackendUnavailable
        If torch is not installed.
    """
    # The first array sets the stream default and the framework of the results.
    first = _arrays(args)[0]
    return call(lambda _first: _run_op(name, args, kwargs), (first,), stream=stream)


def _arrays(value: Any) -> list[Any]:
    """
    List the arrays among a call's arguments, looking inside tuples.

    Parameters
    ----------
    value : Any
        An argument, or a tuple of arguments.

    Returns
    -------
    list
        The DLPack-capable objects, in order.
    """
    if isinstance(value, (tuple, list)):
        return [a for item in value for a in _arrays(item)]
    return [value] if hasattr(value, "__dlpack__") else []


def _as_torch(value: Any) -> Any:
    """
    Convert one argument of a generic-frontend call for the torch frontend.

    Parameters
    ----------
    value : Any
        An array, a list, tuple or named tuple of arrays (an ``IndexPlan``,
        an ``SdfStructure``), or anything else.

    Returns
    -------
    Any
        Arrays as torch tensors (zero-copy over DLPack); other values unchanged.
    """
    import torch

    if isinstance(value, (tuple, list)):
        items = map(_as_torch, value)
        return type(value)(*items) if hasattr(value, "_fields") else type(value)(items)
    from_dlpack: Any = getattr(torch, "from_dlpack")  # noqa: B009
    return from_dlpack(value) if hasattr(value, "__dlpack__") else value


def _run_op(name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    """
    Call ``physicsnemo_ops.torch.<name>`` (inside the caller's stream context).

    Parameters
    ----------
    name : str
        The op's name.
    args : tuple
        Positional arguments of the generic-frontend call.
    kwargs : dict
        Its options.

    Returns
    -------
    Any
        The torch op's results.
    """
    import physicsnemo_ops.torch as pno_torch

    fn = getattr(pno_torch, name)
    return fn(*map(_as_torch, args), **{k: _as_torch(v) for k, v in kwargs.items()})
