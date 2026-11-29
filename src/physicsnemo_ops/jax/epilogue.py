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

"""JAX ``epilogue``: scale, bias, activation, residual and cast after a layer."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jaxtyping import Float

import jax
from physicsnemo_ops.ops.epilogue import EPILOGUE
from physicsnemo_ops.ops.fused_mlp import Activation, resolve_activation

from ._spec import dtype_code, spec
from .fused_mlp import _act


def epilogue(
    y: Float[jax.Array, "... c"],
    *,
    bias: Float[jax.Array, " c"] | None = None,
    activation: str | int | Activation = "identity",
    residual: Float[jax.Array, "... c"] | None = None,
    scale: float | None = None,
    out_dtype: Any = None,
    negative_slope: float = 0.01,
) -> Float[jax.Array, "... c"]:
    """
    Apply ``(act(y * scale + bias) + residual).astype(out_dtype)``.

    The tail of a layer: scale, bias, activation, residual and cast in one
    call. ``fused_mlp`` takes ``scale``, ``residual`` and ``out_dtype``
    directly and applies this to its result.

    Parameters
    ----------
    y : Float[jax.Array, "... c"]
        Input; the last axis is the channel axis.
    bias : Float[jax.Array, " c"] or None, optional
        Per-channel bias, y's dtype.
    activation : str or int or Activation, optional
        As for ``fused_mlp`` (``"identity"`` by default).
    residual : Float[jax.Array, "... c"] or None, optional
        Added after the activation; y's shape, ``out_dtype``.
    scale : float or None, optional
        Multiplies y before the bias (default 1).
    out_dtype : dtype or None, optional
        Output dtype (default: y's).
    negative_slope : float, optional
        Slope for ``leaky_relu``.

    Returns
    -------
    Float[jax.Array, "... c"]
        The result, y's shape, ``out_dtype``.

    Notes
    -----
    Plain ``jax.numpy`` math in float32 (float64 for float64 ``y``), rounded
    once at the end. Differentiated by JAX.
    """
    out_dtype = y.dtype if out_dtype is None else jnp.dtype(out_dtype)
    EPILOGUE.validate(
        spec(y),
        spec(bias) if bias is not None else None,
        spec(residual) if residual is not None else None,
        dtype_code(out_dtype),
        scale,
    )
    acc = jnp.float64 if y.dtype == jnp.float64 else jnp.float32
    z = y.astype(acc)
    if scale is not None:
        z = z * scale
    if bias is not None:
        z = z + bias.astype(acc)
    z = _act(z, int(resolve_activation(activation, "epilogue")), negative_slope)
    if residual is not None:
        z = z + residual.astype(acc)
    return z.astype(out_dtype)
