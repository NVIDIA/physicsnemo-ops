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
Fused MLP as a JAX op.

Dispatches to the backend through ``jax.ffi.ffi_call`` under ``jax.custom_vjp``
when it serves the call; otherwise the forward is composite jnp math and the
backward is ``jax.vjp`` of that composite forward.
"""

from __future__ import annotations

from functools import partial
from typing import Any, cast

import jax.numpy as jnp
import numpy as np
from jaxtyping import Float

import jax
from physicsnemo_ops._core.precision import fused_mlp_backward, fused_mlp_route
from physicsnemo_ops.ops.fused_mlp import (
    _CUDA_DTYPES,
    FUSED_MLP,
    Activation,
    backend_serves,
    resolve_activation,
)

from ._dispatch import use_cuda_path
from ._spec import _DTYPES, spec


def fused_mlp(
    x: Float[jax.Array, "... in_features"],
    weights: list[Float[jax.Array, "out_l in_l"]],
    biases: list[Float[jax.Array, " out_l"] | None] | None = None,
    *,
    activation: str | int | Activation = "silu",
    last_activation: bool = False,
    negative_slope: float = 0.01,
    allow_tf32: bool = True,
    scale: float | None = None,
    residual: Float[jax.Array, "... out_features"] | None = None,
    out_dtype: Any = None,
) -> Float[jax.Array, "... out_features"]:
    """
    Stack of ``Linear -> act`` layers as one op.

    Parameters
    ----------
    x : Float[jax.Array, "... in_features"]
        Input; leading dimensions fold into the row axis.
    weights : list of Float[jax.Array, "out_l in_l"]
        One weight per layer, in ``nn.Linear`` layout, in ``x``'s dtype.
    biases : list of Float[jax.Array, " out_l"] or None, optional
        Per-layer biases; ``None`` entries mean no bias.
    activation : str or int or Activation, optional
        Activation between layers (default ``"silu"``).
    last_activation : bool, optional
        Apply the activation after the last layer too.
    negative_slope : float, optional
        Slope for ``leaky_relu``.
    allow_tf32 : bool, optional
        False runs float32 at full precision (the ``exact`` route).
    scale : float or None, optional
        Multiplies the result (see ``epilogue``).
    residual : Float[jax.Array, "... out_features"] or None, optional
        Added to the scaled result.
    out_dtype : dtype or None, optional
        Output dtype (default: ``x``'s).

    Returns
    -------
    Float[jax.Array, "... out_features"]
        Output in ``x``'s dtype, or ``out_dtype``.

    Notes
    -----
    On CUDA this dispatches to the backend when it serves the call (fp32 at
    TF32 precision); otherwise it runs composite jnp math. Widths are static
    shapes, so everything jits. ``PNO_FUSED_MLP_ROUTE`` picks the path:
    ``auto`` (default), ``exact`` (jnp math at HIGHEST precision, no backend)
    or ``tensor`` (the backend's tensor-core path; a call it cannot serve
    raises). It is read at trace time and at run time by the handler: keep it
    fixed for a process.
    """
    if scale is not None or residual is not None or out_dtype is not None:
        from .epilogue import epilogue

        mlp = fused_mlp(
            x,
            weights,
            biases,
            activation=activation,
            last_activation=last_activation,
            negative_slope=negative_slope,
            allow_tf32=allow_tf32,
        )
        return epilogue(mlp, residual=residual, scale=scale, out_dtype=out_dtype)
    act = int(resolve_activation(activation))
    if biases is None:
        biases = [None] * len(weights)
    FUSED_MLP.validate(
        spec(x),
        [spec(w) for w in weights],
        [spec(b) if b is not None else None for b in biases],
        act,
        last_activation,
    )
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    widths = [x2.shape[1], *(w.shape[0] for w in weights)]
    code = _JAX_DTYPE_CODE.get(jnp.dtype(x2.dtype))
    route = fused_mlp_route()
    strict = route == "exact" or not allow_tf32
    fused = (
        not strict
        and use_cuda_path(x2, *weights, *[b for b in biases if b is not None])
        and code is not None
        and backend_serves(code, widths, False)
    )
    if route == "tensor" and not fused:
        raise ValueError(
            "fused_mlp: PNO_FUSED_MLP_ROUTE=tensor but no tensor-core kernel serves this call "
            f"(dtype {x2.dtype}, widths {widths})"
        )
    if fused:
        y = _fused_mlp(
            x2, tuple(weights), tuple(biases), act, float(negative_slope), bool(last_activation)
        )
    else:
        y = _reference(
            x2, tuple(weights), tuple(biases), act, negative_slope, last_activation, strict
        )
    return cast("jax.Array", y.reshape(*lead, y.shape[-1]))


# Codes of the dtypes the backend computes in on CUDA.
_JAX_DTYPE_CODE = {dtype: code for dtype, code in _DTYPES.items() if code in _CUDA_DTYPES}


def _act(z: jax.Array, act: int, slope: float) -> jax.Array:
    """
    Apply the activation ``act`` in jnp ops.

    Parameters
    ----------
    z : jax.Array
        Pre-activation.
    act : int
        `Activation` code.
    slope : float
        Leaky-ReLU slope.

    Returns
    -------
    jax.Array
        ``act(z)``.
    """
    a = Activation(act)
    if a == Activation.RELU:
        return jax.nn.relu(z)
    if a == Activation.LEAKY_RELU:
        return jax.nn.leaky_relu(z, slope)
    if a == Activation.SILU:
        return jax.nn.silu(z)
    if a == Activation.GELU_TANH:
        return jax.nn.gelu(z, approximate=True)
    if a == Activation.GELU_ERF:
        return jax.nn.gelu(z, approximate=False)
    if a == Activation.SIGMOID:
        return jax.nn.sigmoid(z)
    if a == Activation.TANH:
        return jnp.tanh(z)
    return z


def _reference(x, weights, biases, act, slope, last_act, strict=False):
    """
    Composite jnp forward (fallback and reference).

    Parameters
    ----------
    x : jax.Array
        Input ``[n, in]``.
    weights : tuple of jax.Array
        Per-layer ``(out, in)`` weights.
    biases : tuple of jax.Array or None
        Per-layer biases.
    act : int
        `Activation` code.
    slope : float
        Leaky-ReLU slope.
    last_act : bool
        Activate after the last layer.
    strict : bool
        Run the GEMMs at ``Precision.HIGHEST`` (true fp32) instead of XLA's
        default precision.

    Returns
    -------
    jax.Array
        ``[n, out]``.
    """
    precision = jax.lax.Precision.HIGHEST if strict else None
    h = x
    for l, (w, b) in enumerate(zip(weights, biases, strict=True)):
        h = jnp.matmul(h, w.T, precision=precision)
        if b is not None:
            h = h + b
        if l < len(weights) - 1 or last_act:
            h = _act(h, act, slope)
    return h


def _operands(weights, biases):
    """
    FFI operand lists for the layers.

    Parameters
    ----------
    weights : tuple of jax.Array
        Per-layer ``(out, in)`` weights.
    biases : tuple of jax.Array or None
        Per-layer biases.

    Returns
    -------
    tuple
        ``(weights, bias_buffers, has_bias)``: a one-element dummy stands in
        for a missing bias and ``has_bias`` flags the real ones bit by bit.
    """
    bufs = []
    mask = 0
    for l, (w, b) in enumerate(zip(weights, biases, strict=True)):
        if b is not None:
            bufs.append(b)
            mask |= 1 << l
        else:
            bufs.append(jnp.zeros((1,), w.dtype))
    return tuple(weights), tuple(bufs), mask


def _attrs(widths, act, slope, last_act, has_bias):
    """
    FFI attribute dict shared by the forward and backward handlers.

    Parameters
    ----------
    widths : Sequence[int]
        ``[in_0, out_0, ...]``.
    act : int
        `Activation` code.
    slope : float
        Leaky-ReLU slope.
    last_act : bool
        Activate after the last layer.
    has_bias : int
        Bit l set when layer l has a bias.

    Returns
    -------
    dict
        Keyword attributes for ``jax.ffi.ffi_call``.
    """
    return {
        "layers": np.int64(len(widths) - 1),
        "widths": np.asarray(widths, dtype=np.int64),
        "act": np.int64(act),
        "slope": np.float32(slope),
        "last_act": bool(last_act),
        "has_bias": np.int64(has_bias),
    }


def _scratch_type(nbytes):
    """
    Output buffer for the backend's scratch storage.

    Parameters
    ----------
    nbytes : int
        Bytes the backend asked for (0 = none; one dummy float is still passed).

    Returns
    -------
    jax.ShapeDtypeStruct
        A float32 buffer of at least ``nbytes`` bytes.
    """
    return jax.ShapeDtypeStruct((max(-(-int(nbytes) // 4), 1),), jnp.float32)


def _fwd_ffi(x, weights, biases, act, slope, last_act):
    """
    Backend forward through the ``pno_fused_mlp_fwd`` handler.

    Parameters
    ----------
    x : jax.Array
        Input ``[n, in]``.
    weights : tuple of jax.Array
        Per-layer weights.
    biases : tuple of jax.Array or None
        Per-layer biases.
    act : int
        `Activation` code.
    slope : float
        Leaky-ReLU slope.
    last_act : bool
        Activate after the last layer.

    Returns
    -------
    jax.Array
        ``[n, out]``.
    """
    from physicsnemo_ops import _C

    widths = [x.shape[1], *(w.shape[0] for w in weights)]
    code = int(_JAX_DTYPE_CODE[jnp.dtype(x.dtype)])
    ws_bytes = _C.fused_mlp_fwd_workspace_size(
        x.shape[0], code, widths, int(act), float(slope), bool(last_act)
    )
    ws, bs, mask = _operands(weights, biases)
    types = (jax.ShapeDtypeStruct((x.shape[0], widths[-1]), x.dtype), _scratch_type(ws_bytes))
    outs = jax.ffi.ffi_call("pno_fused_mlp_fwd", types, vmap_method="sequential")(
        x, *ws, *bs, **_attrs(widths, act, slope, last_act, mask)
    )
    return outs[0]


def _bwd_ffi(x, dy, weights, biases, act, slope, last_act):
    """
    Backend backward through the ``pno_fused_mlp_bwd`` handler.

    Parameters
    ----------
    x : jax.Array
        Input ``[n, in]``.
    dy : jax.Array
        Cotangent ``[n, out]``.
    weights : tuple of jax.Array
        Per-layer weights.
    biases : tuple of jax.Array or None
        Per-layer biases.
    act : int
        `Activation` code.
    slope : float
        Leaky-ReLU slope.
    last_act : bool
        Activate after the last layer.

    Returns
    -------
    tuple
        ``(dx, [dW_l float32], [db_l float32])``.
    """
    from physicsnemo_ops import _C

    widths = [x.shape[1], *(w.shape[0] for w in weights)]
    code = int(_JAX_DTYPE_CODE[jnp.dtype(x.dtype)])
    ws_bytes = int(
        _C.fused_mlp_bwd_workspace_size(
            x.shape[0], code, widths, int(act), float(slope), bool(last_act)
        )
    )
    ws, bs, mask = _operands(weights, biases)
    types = (
        jax.ShapeDtypeStruct(x.shape, x.dtype),
        *(jax.ShapeDtypeStruct(w.shape, jnp.float32) for w in weights),
        *(jax.ShapeDtypeStruct((w.shape[0],), jnp.float32) for w in weights),
        _scratch_type(ws_bytes),
    )
    outs = jax.ffi.ffi_call("pno_fused_mlp_bwd", types, vmap_method="sequential")(
        x, dy, *ws, *bs, **_attrs(widths, act, slope, last_act, mask)
    )
    n_layers = len(weights)
    return outs[0], list(outs[1 : 1 + n_layers]), list(outs[1 + n_layers : 1 + 2 * n_layers])


@partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5))
def _fused_mlp(x, weights, biases, act, slope, last_act):
    """
    Backend forward under a custom VJP.

    Parameters
    ----------
    x : jax.Array
        Input ``[n, in]``.
    weights : tuple of jax.Array
        Per-layer weights.
    biases : tuple of jax.Array or None
        Per-layer biases.
    act : int
        `Activation` code (static).
    slope : float
        Leaky-ReLU slope (static).
    last_act : bool
        Activate after the last layer (static).

    Returns
    -------
    jax.Array
        ``[n, out]``.
    """
    return _fwd_ffi(x, weights, biases, act, slope, last_act)


def _vjp_fwd(x, weights, biases, act, slope, last_act):
    """
    Custom-VJP forward rule: calls the wrapped op, saves x and the params.

    Parameters
    ----------
    x : jax.Array
        Input.
    weights : tuple of jax.Array
        Per-layer weights.
    biases : tuple of jax.Array or None
        Per-layer biases.
    act : int
        `Activation` code.
    slope : float
        Leaky-ReLU slope.
    last_act : bool
        Activate after the last layer.

    Returns
    -------
    tuple
        Primal output and residuals ``(x, weights, biases)``.
    """
    return _fused_mlp(x, weights, biases, act, slope, last_act), (x, weights, biases)


def _vjp_bwd(act, slope, last_act, res, dy):
    """
    Custom-VJP backward rule: backend, else ``jax.vjp`` of the composite forward.

    Parameters
    ----------
    act : int
        `Activation` code.
    slope : float
        Leaky-ReLU slope.
    last_act : bool
        Activate after the last layer.
    res : tuple
        Residuals ``(x, weights, biases)``.
    dy : jax.Array
        Output cotangent.

    Returns
    -------
    tuple
        Cotangents for ``(x, weights, biases)``.
    """
    x, weights, biases = res
    widths = [x.shape[1], *(w.shape[0] for w in weights)]
    code = _JAX_DTYPE_CODE.get(jnp.dtype(x.dtype))
    fused = fused_mlp_backward() == "backend"
    if (
        fused
        and fused_mlp_route() == "tensor"
        and (code is None or not backend_serves(code, widths, True))
    ):
        # The forward call cannot know a gradient follows, so the backward is
        # checked here.
        raise ValueError(
            "fused_mlp: PNO_FUSED_MLP_ROUTE=tensor but no tensor-core backward kernel serves "
            f"this call (dtype {x.dtype}, widths {widths})"
        )
    if fused and code is not None and backend_serves(code, widths, True):
        dx, dws, dbs = _bwd_ffi(x, dy, weights, biases, act, slope, last_act)
        dws = tuple(d.astype(w.dtype) for d, w in zip(dws, weights, strict=True))
        dbs = tuple(
            d.astype(b.dtype) if b is not None else None for d, b in zip(dbs, biases, strict=True)
        )
        return dx, dws, dbs
    _, vjp = jax.vjp(lambda a, w, b: _reference(a, w, b, act, slope, last_act), x, weights, biases)
    return vjp(dy)


_fused_mlp.defvjp(_vjp_fwd, _vjp_bwd)
