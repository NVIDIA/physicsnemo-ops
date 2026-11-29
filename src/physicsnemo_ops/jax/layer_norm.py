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
JAX layer norm and RMS norm over the last axis, with an optional residual add.

Plain jnp math; XLA fuses it with its neighbours.
"""

from __future__ import annotations

import jax.numpy as jnp

import jax
from physicsnemo_ops.ops.layer_norm import LAYER_NORM, RMS_NORM

from ._spec import spec


def layer_norm(
    x: jax.Array,
    weight: jax.Array | None = None,
    bias: jax.Array | None = None,
    *,
    eps: float = 1e-5,
    residual: jax.Array | None = None,
    return_residual: bool = False,
):
    """
    Layer norm over the last axis, with an optional residual add.

    Parameters
    ----------
    x : jax.Array
        ``[..., C]`` input.
    weight, bias : jax.Array or None, optional
        ``[C]`` affine parameters.
    eps : float, optional
        Variance epsilon.
    residual : jax.Array or None, optional
        Same shape as x; added to x before normalizing.
    return_residual : bool, optional
        Also return ``h = x + residual``.

    Returns
    -------
    jax.Array or tuple
        ``out``, or ``(out, h)``.
    """
    return _norm(x, weight, bias, residual, eps, False, return_residual)


def rms_norm(
    x: jax.Array,
    weight: jax.Array | None = None,
    *,
    eps: float = 1e-5,
    residual: jax.Array | None = None,
    return_residual: bool = False,
):
    """
    RMS norm over the last axis, with an optional residual add.

    Parameters
    ----------
    x : jax.Array
        ``[..., C]`` input.
    weight : jax.Array or None, optional
        ``[C]`` scale.
    eps : float, optional
        Epsilon added to the mean square.
    residual : jax.Array or None, optional
        Same shape as x; added to x before normalizing.
    return_residual : bool, optional
        Also return ``h = x + residual``.

    Returns
    -------
    jax.Array or tuple
        ``out``, or ``(out, h)``.
    """
    return _norm(x, weight, None, residual, eps, True, return_residual)


def _norm(x, weight, bias, residual, eps, rms, return_residual):
    """
    Shared body of :func:`layer_norm` and :func:`rms_norm`.

    Parameters
    ----------
    x : jax.Array
        ``[..., C]`` input.
    weight, bias, residual : jax.Array or None
        Optional terms.
    eps : float
        Variance epsilon.
    rms : bool
        RMS norm.
    return_residual : bool
        Also return ``h = x + residual``.

    Returns
    -------
    jax.Array or tuple
        ``out``, or ``(out, h)``.

    Raises
    ------
    TypeError
        On a non-floating x.
    ValueError
        On shape mismatches.
    """
    # asarray: a NumPy or Python term gets the dtype JAX would give it.
    weight, bias, residual = (
        None if t is None else jnp.asarray(t) for t in (weight, bias, residual)
    )
    terms = (None if t is None else spec(t) for t in (weight, bias, residual))
    (RMS_NORM if rms else LAYER_NORM).validate(spec(x), *terms)
    h = x + residual if residual is not None else x
    acc = jnp.promote_types(x.dtype, jnp.float32)
    hf = h.astype(acc)
    centered = hf if rms else hf - jnp.mean(hf, axis=-1, keepdims=True)
    y = centered * jax.lax.rsqrt(jnp.mean(centered * centered, axis=-1, keepdims=True) + eps)
    if weight is not None:
        y = y * weight.astype(acc)
    if bias is not None:
        y = y + bias.astype(acc)
    out = y.astype(x.dtype)
    return (out, h) if return_residual else out
