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
Abstract ``fused_mlp`` op definition, the one every frontend consumes.

    fused_mlp(x[..., C0], weights=[W_0[C1, C0], ..., W_{L-1}[CL, C_{L-1}]],
              biases=[b_0[C1] | None, ...], activation, last_activation)
        -> y[..., CL]

    h_0 = x;  z_l = h_l @ W_l^T + b_l;  h_{l+1} = act(z_l)
    y = h_L (act applied after the last layer only when last_activation)

A stack of ``nn.Linear`` layers with an elementwise activation between them,
evaluated as one op.

Notes
-----
Semantics shared by all frontends:

* ``x`` is float16, bfloat16, float32 or float64; its leading dimensions are
  independent rows. One or more layers, all operands on one device.
* Weights and biases have ``x``'s dtype. The torch frontend also takes
  them in another of the four dtypes inside an autocast region, as
  ``F.linear`` does, and computes in ``x``'s.
* Weights are in ``nn.Linear`` layout ``(out_features, in_features)``.
  Widths are arbitrary. When the backend does not serve a configuration
  (`backend_serves`), the frontends fall back to composite framework math.
  ``PNO_FUSED_MLP_ROUTE`` is ``auto`` (default), ``exact`` (composite math,
  strict fp32) or ``tensor`` (the backend; a call it cannot serve raises).
* Precision: fp32 inputs run at TF32 precision on the backend (~1e-3-class
  relative error); ``allow_tf32=False`` (torch) or
  ``PNO_FUSED_MLP_ROUTE=exact`` routes fp32 to the composite path with
  strict fp32 GEMMs. Results can differ from a stack of separate layers at
  the rounding-noise level.
* Determinism: forward and gradients are bitwise reproducible at fixed
  shape, device, and build.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import IntEnum
from typing import Any

from physicsnemo_ops._core.array import ArraySpec, same_device
from physicsnemo_ops._core.dtypes import DType, dtype_name
from physicsnemo_ops._core.registry import OpDef, register

# Dtypes the backend computes in, per device kind.
_CUDA_DTYPES = (DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32)
_CPU_DTYPES = (DType.FLOAT32, DType.FLOAT64)


class Activation(IntEnum):
    """Elementwise activation between layers (integer codes)."""

    IDENTITY = 0
    RELU = 1
    LEAKY_RELU = 2
    SILU = 3
    GELU_TANH = 4
    GELU_ERF = 5
    SIGMOID = 6
    TANH = 7


_ALIASES = {
    "identity": Activation.IDENTITY,
    "none": Activation.IDENTITY,
    "linear": Activation.IDENTITY,
    "relu": Activation.RELU,
    "leaky_relu": Activation.LEAKY_RELU,
    "leakyrelu": Activation.LEAKY_RELU,
    "silu": Activation.SILU,
    "swish": Activation.SILU,
    "gelu": Activation.GELU_ERF,  # torch.nn.GELU default (approximate="none")
    "gelu_erf": Activation.GELU_ERF,
    "gelu_tanh": Activation.GELU_TANH,
    "sigmoid": Activation.SIGMOID,
    "tanh": Activation.TANH,
}


def resolve_activation(activation: str | int | Activation, op: str = "fused_mlp") -> Activation:
    """
    Map a user-facing activation spec to the `Activation` enum.

    Parameters
    ----------
    activation : str or int or Activation
        Name (``"silu"``, ``"gelu"``, ``"gelu_tanh"``, ``"relu"``,
        ``"leaky_relu"``, ``"sigmoid"``, ``"tanh"``, ``"identity"``), the
        enum, or its integer code.
    op : str, optional
        Name of the calling op, for the error message.

    Returns
    -------
    Activation
        The resolved activation.

    Raises
    ------
    ValueError
        If the name or code is unknown.
    """
    if isinstance(activation, Activation):
        return activation
    if isinstance(activation, str):
        key = activation.lower()
        if key not in _ALIASES:
            raise ValueError(f"{op}: unknown activation {activation!r}; one of {sorted(_ALIASES)}")
        return _ALIASES[key]
    try:
        return Activation(int(activation))
    except ValueError as e:
        raise ValueError(f"{op}: unknown activation code {activation!r}") from e


_limits: dict[str, Any] | None = None


def load_limits() -> None:
    """
    Read what the backend serves on CUDA (once).

    The torch frontend calls this at import: ``backend_serves`` runs under
    ``torch.compile`` tracing, which cannot call into the backend.
    """
    global _limits
    from physicsnemo_ops import _backend

    # The module itself, not the `_C` proxy: PNO_IMPL may enable the backend later.
    module = _backend._load()
    if _limits is None and module is not None:
        _limits = dict(module.fused_mlp_limits())


def backend_max_layers() -> int | None:
    """
    Return the most layers the backend runs as one op.

    Returns
    -------
    int or None
        The backend's limit; None without the backend (deeper stacks run
        as framework math in any case).
    """
    if _limits is None:
        load_limits()
    return int(_limits["max_layers"]) if _limits is not None else None


def backend_alignment() -> int:
    """
    Return the byte alignment the backend needs for its operands.

    Returns
    -------
    int
        Bytes; 1 without the backend.
    """
    if _limits is None:
        load_limits()
    return int(_limits["alignment"]) if _limits is not None else 1


def backend_serves(dtype: DType, widths: Sequence[Any], backward: bool) -> bool:
    """
    Report whether the backend serves a configuration on CUDA.

    Parameters
    ----------
    dtype : DType
        Operand dtype.
    widths : Sequence[int]
        ``[in_0, out_0, ..., out_{L-1}]`` (``L + 1`` entries; symbolic ints
        are fine).
    backward : bool
        Ask about the backward instead of the forward.

    Returns
    -------
    bool
        False when the frontends should fall back (or without the backend).
    """
    from physicsnemo_ops import _backend

    if not _backend.enabled():
        return False
    if _limits is None:
        load_limits()
    assert _limits is not None  # noqa: S101 (the backend is enabled, so it loaded)
    limit = _limits["max_width"].get(int(dtype), (0, 0))[1 if backward else 0]
    if len(widths) - 1 > _limits["max_layers"]:
        return False
    for width in widths:
        if width < 1 or width > limit:
            return False
    return True


def require_backend_dtype(dtype: Any, cuda: bool) -> None:
    """
    Reject a dtype the backend does not compute in.

    Parameters
    ----------
    dtype : DType or Any
        Operand dtype (a framework dtype without a `DType` code is rejected).
    cuda : bool
        Whether the operands are on CUDA (else on the host).

    Raises
    ------
    TypeError
        If the backend does not compute in ``dtype`` on that device kind.
    """
    if dtype not in (_CUDA_DTYPES if cuda else _CPU_DTYPES):
        served = "f16/bf16/f32 on CUDA" if cuda else "float32/float64 on CPU"
        raise TypeError(f"fused_mlp: the backend supports {served}, got {dtype_name(dtype)}")


def _abstract_eval(
    x_shape: tuple[int, ...], x_dtype: DType, out_features: int
) -> tuple[tuple[int, ...], DType]:
    """
    Compute the output shape and dtype.

    Parameters
    ----------
    x_shape : tuple of int
        Input shape ``(..., C0)``.
    x_dtype : DType
        Input dtype.
    out_features : int
        Width of the last layer.

    Returns
    -------
    tuple
        ``((..., out_features), x_dtype)``.
    """
    return (*x_shape[:-1], out_features), x_dtype


def _validate_operand(name: str, operand: ArraySpec, x: ArraySpec, mixed_dtypes: bool) -> None:
    """
    Validate one weight or bias against the input (dtype, device, contiguity).

    Parameters
    ----------
    name : str
        How error messages name the operand, e.g. ``"weights[0]"``.
    operand : ArraySpec
        The weight or bias.
    x : ArraySpec
        The input.
    mixed_dtypes : bool
        Accept any supported dtype instead of requiring ``x``'s.

    Raises
    ------
    TypeError
        On dtype problems.
    ValueError
        On device or contiguity problems.
    """
    if operand.dtype not in FUSED_MLP.data_dtypes:
        raise TypeError(f"fused_mlp: {name} has unsupported dtype {dtype_name(operand.dtype)}")
    if not mixed_dtypes and operand.dtype != x.dtype:
        raise TypeError(
            f"fused_mlp: {name} dtype {dtype_name(operand.dtype)} != x dtype {dtype_name(x.dtype)}"
        )
    if not same_device(operand, x):
        raise ValueError("fused_mlp: all operands must be on x's device")
    if not operand.is_c_contiguous():
        raise ValueError(f"fused_mlp: {name} must be C-contiguous")


def _validate(
    x: ArraySpec,
    weights: Sequence[ArraySpec],
    biases: Sequence[ArraySpec | None],
    activation: Activation | int,
    last_activation: bool,
    *,
    mixed_dtypes: bool = False,
) -> None:
    """
    Validate fused_mlp arguments (layer chain, dtypes, devices, contiguity).

    Parameters
    ----------
    x : ArraySpec
        Input ``(..., C0)``.
    weights : Sequence[ArraySpec]
        Per-layer weights ``(out, in)``; ``in`` must chain from ``x``.
    biases : Sequence[ArraySpec or None]
        Per-layer biases ``(out,)`` or None.
    activation : Activation or int
        Activation code (resolved by `resolve_activation`).
    last_activation : bool
        Whether the activation follows the last layer.
    mixed_dtypes : bool, optional
        Accept weights and biases in any supported dtype. A frontend passes
        True when it converts them to ``x``'s dtype itself; otherwise they
        must already have ``x``'s dtype.

    Raises
    ------
    ValueError
        On shape/device/contiguity/layer-count problems.
    TypeError
        On dtype problems.
    """
    del activation, last_activation
    if x.ndim < 1:
        raise ValueError("fused_mlp: x must have at least one dimension")
    if x.dtype not in FUSED_MLP.data_dtypes:
        raise TypeError(f"fused_mlp: unsupported dtype {dtype_name(x.dtype)}")
    layers = len(weights)
    if layers < 1:
        raise ValueError("fused_mlp: at least one layer is needed")
    if x.shape[-1] < 1:
        raise ValueError("fused_mlp: x needs at least one feature")
    if len(biases) != layers:
        raise ValueError("fused_mlp: biases must have one entry per layer (None allowed)")
    if not x.is_c_contiguous():
        raise ValueError("fused_mlp: x must be C-contiguous")
    width = x.shape[-1]
    for l, (w, b) in enumerate(zip(weights, biases, strict=True)):
        if w.ndim != 2 or w.shape[1] != width:
            raise ValueError(
                f"fused_mlp: weights[{l}] must be (out, {width}) in nn.Linear layout, "
                f"got {tuple(w.shape)}"
            )
        if w.shape[0] < 1:
            raise ValueError(f"fused_mlp: weights[{l}] has no output features")
        _validate_operand(f"weights[{l}]", w, x, mixed_dtypes)
        if b is not None:
            if tuple(b.shape) != (w.shape[0],):
                raise ValueError(f"fused_mlp: biases[{l}] must have shape {(w.shape[0],)}")
            _validate_operand(f"biases[{l}]", b, x, mixed_dtypes)
        width = w.shape[0]


FUSED_MLP = register(
    OpDef(
        name="fused_mlp",
        data_dtypes=(DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32, DType.FLOAT64),
        index_dtypes=(),
        abstract_eval=_abstract_eval,
        validate=_validate,
        # The frontends size their own workspace.
        workspace_bytes=None,
        notes=__doc__ or "",
    )
)
