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
Zero-copy extraction of device-tensor metadata from arbitrary Python objects.

Order of preference:

1. ``__cuda_array_interface__`` (CAI v2/v3) — CuPy, PyTorch, ...
2. ``__dlpack__`` — via the compiled ``_C.dlpack_view`` helper (or torch,
   without the backend), which passes
   our stream to the producer so the producer inserts any synchronization the
   DLPack protocol requires.

The returned view is non-owning: it keeps a reference to the producing object
(``owner``) and the caller must keep the view (or the object) alive until the
work launched on the stream has been enqueued referencing those pointers.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Any

from .dtypes import DType, from_typestr, itemsize


@dataclass(frozen=True)
class DeviceArrayView:
    """
    Non-owning view of a device tensor's metadata.

    Attributes
    ----------
    ptr : int
        Raw device pointer to the first element (``0`` for null data
        pointers).
    shape : tuple[int, ...]
        Extent of each dimension.
    strides : tuple[int, ...] or None
        Stride of each dimension in ELEMENTS (not bytes); ``None`` means
        C-contiguous.
    dtype : DType
        Element dtype code shared with the compiled backend.
    device_id : int
        CUDA device ordinal; ``-1`` if the producer's protocol doesn't
        expose it (CAI).
    owner : Any
        The producing object, held so the caller can keep the underlying
        memory alive for the lifetime of the view.
    """

    ptr: int
    shape: tuple[int, ...]
    strides: tuple[int, ...] | None  # in ELEMENTS; None means C-contiguous
    dtype: DType
    device_id: int  # -1 if the producer's protocol doesn't expose it (CAI)
    owner: Any

    @property
    def ndim(self) -> int:
        """
        Number of dimensions.

        Returns
        -------
        int
            Length of ``shape``.
        """
        return len(self.shape)

    @property
    def numel(self) -> int:
        """
        Total number of elements.

        Returns
        -------
        int
            Product of ``shape``.
        """
        return math.prod(self.shape)

    def is_c_contiguous(self) -> bool:
        """
        Check whether the view describes a C-contiguous layout.

        Returns
        -------
        bool
            True if ``strides`` is ``None`` or matches the packed row-major
            strides for ``shape``; size-1 dimensions may have any stride.
        """
        if self.strides is None:
            return True
        expected = 1
        for size, stride in zip(reversed(self.shape), reversed(self.strides), strict=True):
            if size != 1 and stride != expected:
                return False
            expected *= size
        return True


#: ``device_id`` of an array in host memory.
CPU_DEVICE = -2


@dataclass(frozen=True)
class ArraySpec:
    """
    What an op definition needs to know about an array: no data, no framework.

    The op definitions in ``physicsnemo_ops.ops`` validate calls and infer
    output shapes from these. Each frontend builds them from its own arrays
    (``torch/_spec.py``, ``jax/_spec.py``); a `DeviceArrayView` has the same
    attributes and can be passed wherever an ``ArraySpec`` is expected.

    Attributes
    ----------
    shape : tuple[int, ...]
        Array shape.
    dtype : DType or Any
        Element dtype. A dtype with no `DType` code is kept as the framework's
        own dtype object, so definitions reject it with a clear message.
    strides : tuple[int, ...] or None
        Strides in elements; ``None`` means C-contiguous. Frontends that make
        their inputs contiguous themselves leave this ``None``.
    device_id : int or str
        CUDA device ordinal, `CPU_DEVICE` for host memory, ``-1`` when
        unknown, or a framework's name for any other device (compared for
        equality only).
    """

    shape: tuple[int, ...]
    dtype: Any
    strides: tuple[int, ...] | None = None
    device_id: int | str = -1

    @property
    def ndim(self) -> int:
        """
        Number of dimensions.

        Returns
        -------
        int
            Length of ``shape``.
        """
        return len(self.shape)

    @property
    def numel(self) -> int:
        """
        Total number of elements.

        Returns
        -------
        int
            Product of ``shape``.
        """
        return math.prod(self.shape)

    def is_c_contiguous(self) -> bool:
        """
        Check whether the layout is C-contiguous.

        Returns
        -------
        bool
            True if ``strides`` is ``None`` or matches the packed row-major
            strides for ``shape``; size-1 dimensions may have any stride.
        """
        if self.strides is None:
            return True
        expected = 1
        for size, stride in zip(reversed(self.shape), reversed(self.strides), strict=True):
            if size != 1 and stride != expected:
                return False
            expected *= size
        return True


def same_device(*arrays: ArraySpec | DeviceArrayView) -> bool:
    """
    Report whether arrays are on one device.

    Parameters
    ----------
    *arrays : ArraySpec or DeviceArrayView
        Arrays to compare.

    Returns
    -------
    bool
        False if two arrays report different devices. An array whose device
        is unknown (``device_id == -1``) is not compared.
    """
    return len({a.device_id for a in arrays if a.device_id != -1}) <= 1


def as_device_view(obj: Any, stream: int) -> DeviceArrayView:
    """
    Extract a `DeviceArrayView` from any CAI- or DLPack-capable object.

    Parameters
    ----------
    obj : Any
        Object exposing ``__cuda_array_interface__`` or ``__dlpack__``.
    stream : int
        The CUDA stream the caller will launch on, as a raw ``cudaStream_t``
        handle. It is forwarded to ``__dlpack__(stream=...)`` so DLPack
        producers can order their work against it.

    Returns
    -------
    DeviceArrayView
        Non-owning view of the object's device memory, with ``obj`` retained
        as ``owner``.

    Raises
    ------
    TypeError
        If ``obj`` exposes neither ``__cuda_array_interface__`` nor
        ``__dlpack__``.

    Notes
    -----
    CAI producers that export a ``stream`` key different from ``stream`` are
    the caller's responsibility to synchronize (in practice the frontends
    resolve the launch stream *from the producing framework*, so the streams
    coincide).
    """
    cai = getattr(obj, "__cuda_array_interface__", None)
    if cai is not None:
        try:
            return _from_cai(obj, cai)
        except TypeError:
            # CAI cannot represent bfloat16 (typestr '<V2'); fall back to
            # DLPack when the producer speaks it too (torch does).
            if not hasattr(obj, "__dlpack__"):
                raise
    if hasattr(obj, "__dlpack__"):
        return _from_dlpack(obj, stream)
    raise TypeError(
        f"{type(obj).__name__} exposes neither __cuda_array_interface__ nor "
        "__dlpack__; cannot use it with physicsnemo_ops"
    )


def _from_cai(obj: Any, cai: dict[str, Any]) -> DeviceArrayView:
    """
    Build a view from an object's ``__cuda_array_interface__`` mapping.

    Parameters
    ----------
    obj : Any
        The producing object, retained as ``owner``.
    cai : dict[str, Any]
        The object's ``__cuda_array_interface__`` dictionary.

    Returns
    -------
    DeviceArrayView
        View with byte strides converted to element strides and
        ``device_id`` set to ``-1`` (CAI does not expose the device
        ordinal).

    Raises
    ------
    TypeError
        If the interface's typestr maps to no supported dtype.
    ValueError
        If any stride is not a multiple of the element size.
    """
    ptr, _readonly = cai["data"]
    shape = tuple(int(s) for s in cai["shape"])
    dtype = from_typestr(cai["typestr"])
    strides_bytes = cai.get("strides")
    strides: tuple[int, ...] | None = None
    if strides_bytes is not None:
        size = itemsize(dtype)
        if any(s % size for s in strides_bytes):
            raise ValueError("strides are not a multiple of the element size")
        strides = tuple(s // size for s in strides_bytes)
    ptr_int = int(ptr) if ptr is not None else 0
    # CAI omits the device ordinal; recover it (the producer's DLPack device,
    # else the backend's pointer query) so a multi-GPU producer's array
    # launches on the GPU the data lives on, not whatever device is current.
    # -1 (unknown) falls back to current.
    device_id = _device_of(obj, ptr_int)
    return DeviceArrayView(
        ptr=ptr_int,
        shape=shape,
        strides=strides,
        dtype=dtype,
        device_id=device_id,
        owner=obj,
    )


def _device_of(obj: Any, ptr: int) -> int:
    """
    Find the CUDA device ordinal an array's memory lives on.

    Parameters
    ----------
    obj : Any
        The producing object.
    ptr : int
        Its data pointer (0 for empty arrays).

    Returns
    -------
    int
        The ordinal, or -1 when unknown (empty arrays; no DLPack device and
        no backend to ask).
    """
    if not ptr:
        return -1
    dlpack_device = getattr(obj, "__dlpack_device__", None)
    if dlpack_device is not None:
        with contextlib.suppress(Exception):  # a producer without a usable answer
            return int(dlpack_device()[1])
    from physicsnemo_ops import _backend

    if _backend.enabled():
        return int(_backend.module().device_of_pointer(ptr))
    return -1


def _from_dlpack(obj: Any, stream: int) -> DeviceArrayView:
    """
    Build a view via the compiled ``_C.dlpack_view`` helper.

    Parameters
    ----------
    obj : Any
        The producing object, retained as ``owner``.
    stream : int
        Raw ``cudaStream_t`` handle, passed to the producer's
        ``__dlpack__(stream=...)`` so the producer inserts any
        synchronization the DLPack protocol requires.

    Returns
    -------
    DeviceArrayView
        View built from the DLPack tensor's metadata, including the
        producer-reported ``device_id``. Its ``owner`` retains both ``obj`` and
        the DLPack capsule: per the protocol the buffer's lifetime is tied to
        the capsule (not ``obj``), so the capsule must outlive the launched
        work — dropping it runs the producer's deleter.
    """
    from physicsnemo_ops import _C, _backend

    if not _backend.enabled():
        return _from_dlpack_torch(obj)
    # DLPack's CUDA protocol reserves 1 for the legacy default stream and
    # forbids a raw 0 handle (torch raises on it).
    ptr, shape, strides, dtype_code, device_id, capsule = _C.dlpack_view(
        obj, 1 if stream == 0 else stream
    )
    return DeviceArrayView(
        ptr=ptr,
        shape=tuple(shape),
        strides=tuple(strides) if strides is not None else None,
        dtype=DType(dtype_code),
        device_id=device_id,
        owner=(obj, capsule),
    )


def _from_dlpack_torch(obj: Any) -> DeviceArrayView:
    """
    Build a view from DLPack through torch (no compiled backend).

    Without the backend the generic frontend runs its ops through torch, so
    torch is installed whenever this view can be used.

    Parameters
    ----------
    obj : Any
        The producing object (a torch tensor, or any DLPack producer).

    Returns
    -------
    DeviceArrayView
        View of the tensor's metadata; ``owner`` retains ``obj`` and the
        torch tensor.

    Raises
    ------
    TypeError
        If the dtype has no ``DType`` code.
    """
    from physicsnemo_ops._backend import BackendUnavailable

    try:
        import torch
    except ImportError:
        raise BackendUnavailable(
            "physicsnemo_ops: reading a DLPack array without the compiled backend needs PyTorch"
        ) from None
    from_dlpack: Any = getattr(torch, "from_dlpack")  # noqa: B009 (untyped in some stubs)
    t = obj if isinstance(obj, torch.Tensor) else from_dlpack(obj)
    try:
        dtype = DType[str(t.dtype).removeprefix("torch.").upper()]
    except KeyError:
        raise TypeError(f"unsupported dtype {t.dtype}") from None
    return DeviceArrayView(
        ptr=t.data_ptr(),
        shape=tuple(t.shape),
        strides=tuple(t.stride()),
        dtype=dtype,
        device_id=t.device.index if t.device.index is not None else -1,
        owner=(obj, t),
    )
