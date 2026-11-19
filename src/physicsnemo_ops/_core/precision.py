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
Precision and route policy shared by the frontends.

fp32 precision classes (attention family; only float32 inputs are affected):

* ``"ieee"``: exact fp32 products.
* ``"tf32"``: TF32 tensor-core products (~1e-3 relative error). The default.
* ``"tf32x3"``: fp32-class accuracy from TF32 products.

A call's precision is its explicit ``precision=`` (or the ``allow_tf32=``
alias), else ``"ieee"`` when the op's route is ``exact``, else ``"tf32"``.
Framework TF32 flags are not consulted.

Environment knobs, all read and validated here on every call. Set them before
the first op runs: the backend reads its copy of ``PNO_ATTN_ROUTE`` once.

* ``PNO_ATTN_ROUTE``: comma-separated ``<op>=<route>`` items, plus at most
  one bare ``<route>`` for every op not named. ``PNO_FUSED_MLP_ROUTE``: one
  route. Routes are ``auto`` (default: the backend where it serves the call,
  else framework math), ``exact`` (exact fp32, also without the backend) and
  ``tensor`` (the backend's tensor-core path; needs the backend, and a call
  it cannot serve raises).
* ``PNO_ATTN_BWD``: ``backend`` (default), ``aten`` or ``composite``.
  ``PNO_FUSED_MLP_BWD``: ``backend`` (default) or ``composite``.
"""

from __future__ import annotations

import os
from typing import Literal

PrecisionName = Literal["ieee", "tf32x3", "tf32"]

#: Precision codes passed to the backend.
PRECISION_CODE: dict[str, int] = {"ieee": 0, "tf32x3": 1, "tf32": 2}

#: Values of the route knobs.
ROUTE_VALUES = ("auto", "exact", "tensor")

#: Op names ``PNO_ATTN_ROUTE`` accepts.
ATTN_ROUTE_OPS = (
    "slice_encode",
    "slice_decode",
    "slice_reduce",
    "slice_reduce_bwd",
    "slice_apply",
    "lse_reduce",
    "sdpa",
    "sdpa_bwd",
    "apply",
    "lse_reduce_bwd",
    "apply_bwd",
)


def _env_choice(name: str, values: tuple[str, ...]) -> str:
    """
    Read an environment knob that takes one of a few values.

    Parameters
    ----------
    name : str
        Environment variable.
    values : tuple of str
        Allowed values; the first is the default.

    Returns
    -------
    str
        The value (the default when unset or empty).

    Raises
    ------
    ValueError
        On any other value.
    """
    value = os.environ.get(name, "") or values[0]
    if value not in values:
        raise ValueError(f"{name}={value!r} is not valid; use one of {', '.join(values)}")
    return value


def _need_backend(name: str, value: str) -> None:
    """
    Reject route ``tensor`` when the backend is not in use.

    Parameters
    ----------
    name : str
        Environment variable (error message).
    value : str
        The route.

    Raises
    ------
    ValueError
        For route ``tensor`` without the backend.
    """
    from physicsnemo_ops import _backend

    if value == "tensor" and not _backend.enabled():
        raise ValueError(f"{name}: route 'tensor' needs the compiled backend")


def attention_route(route_op: str) -> str:
    """
    Return the ``PNO_ATTN_ROUTE`` route of one op.

    Parameters
    ----------
    route_op : str
        One of ``ATTN_ROUTE_OPS``.

    Returns
    -------
    str
        ``"auto"``, ``"exact"`` or ``"tensor"``.

    Raises
    ------
    ValueError
        On an unknown op or route, an op given twice, more than one bare
        route, or route ``tensor`` without the backend.
    """
    routes: dict[str, str] = {}
    for item in os.environ.get("PNO_ATTN_ROUTE", "").split(","):
        key, eq, value = (part.strip() for part in item.partition("="))
        if not key and not eq:
            continue  # an empty item, e.g. a trailing comma
        if not key:
            raise ValueError(f"PNO_ATTN_ROUTE: bad item {item.strip()!r} (expected <op>=<route>)")
        if not eq:  # a bare route: every op not named
            key, value = "", key
        elif key not in ATTN_ROUTE_OPS:
            raise ValueError(
                f"PNO_ATTN_ROUTE: unknown op {key!r} (valid: {', '.join(ATTN_ROUTE_OPS)})"
            )
        if value not in ROUTE_VALUES:
            raise ValueError(
                f"PNO_ATTN_ROUTE: {value!r} is not a route; use one of {', '.join(ROUTE_VALUES)}"
            )
        if key in routes:
            which = f"op {key!r}" if key else "a bare route"
            raise ValueError(f"PNO_ATTN_ROUTE: {which} given more than once")
        routes[key] = value
    route = routes.get(route_op, routes.get("", "auto"))
    _need_backend("PNO_ATTN_ROUTE", route)
    return route


def fused_mlp_route() -> str:
    """
    Return the ``PNO_FUSED_MLP_ROUTE`` route.

    Returns
    -------
    str
        ``"auto"``, ``"exact"`` or ``"tensor"``.

    Raises
    ------
    ValueError
        On any other value, or route ``tensor`` without the backend.
    """
    route = _env_choice("PNO_FUSED_MLP_ROUTE", ROUTE_VALUES)
    _need_backend("PNO_FUSED_MLP_ROUTE", route)
    return route


def attention_backward() -> str:
    """
    Return the ``PNO_ATTN_BWD`` choice.

    Returns
    -------
    str
        ``"backend"`` (default: the backend's backward where it serves the
        call), ``"aten"`` or ``"composite"``.

    Raises
    ------
    ValueError
        On any other value.
    """
    return _env_choice("PNO_ATTN_BWD", ("backend", "aten", "composite"))


def fused_mlp_backward() -> str:
    """
    Return the ``PNO_FUSED_MLP_BWD`` choice.

    Returns
    -------
    str
        ``"backend"`` (default) or ``"composite"``.

    Raises
    ------
    ValueError
        On any other value.
    """
    return _env_choice("PNO_FUSED_MLP_BWD", ("backend", "composite"))


def _explicit_precision(
    op: str, precision: str | None, allow_tf32: bool | None
) -> PrecisionName | None:
    """
    Merge the ``precision`` argument with its ``allow_tf32`` alias.

    Parameters
    ----------
    op : str
        Public op name (error messages).
    precision : str or None
        ``"ieee"``, ``"tf32x3"``, ``"tf32"``, or None.
    allow_tf32 : bool or None
        Alias: True -> ``"tf32"``, False -> ``"ieee"``.

    Returns
    -------
    str or None
        The explicit precision, or None when the call left it unset.

    Raises
    ------
    ValueError
        On an unknown name or when both arguments disagree.
    """
    if precision is not None and precision not in PRECISION_CODE:
        raise ValueError(
            f"{op}: precision must be one of {sorted(PRECISION_CODE)} or None, got {precision!r}"
        )
    alias: PrecisionName | None = None
    if allow_tf32 is not None:
        alias = "tf32" if allow_tf32 else "ieee"
    if precision is not None and alias is not None and precision != alias:
        raise ValueError(f"{op}: precision={precision!r} conflicts with allow_tf32={allow_tf32!r}")
    return precision if precision is not None else alias  # type: ignore[return-value]


def resolve_precision(
    op: str,
    route_op: str,
    precision: str | None,
    allow_tf32: bool | None,
) -> PrecisionName:
    """
    Resolve a call's fp32 precision to an explicit name.

    Parameters
    ----------
    op : str
        Public op name (error messages).
    route_op : str
        The op's ``PNO_ATTN_ROUTE`` name.
    precision : str or None
        Per-call ``precision=``.
    allow_tf32 : bool or None
        Per-call alias.

    Returns
    -------
    str
        ``"ieee"``, ``"tf32x3"``, or ``"tf32"``.
    """
    explicit = _explicit_precision(op, precision, allow_tf32)
    route = attention_route(route_op)  # always read: a bad knob raises on every call
    if explicit is not None:
        return explicit
    return "ieee" if route == "exact" else "tf32"


def backward_policy(
    route_op: str, fp32: bool, precision: PrecisionName, cuda: bool = True
) -> tuple[PrecisionName, bool]:
    """
    Apply a backward op's route to the forward's resolved precision.

    Route ``exact`` runs the backward at ``"ieee"`` whatever the forward
    resolved to; route ``tensor`` requires tensor cores, so the caller must
    raise instead of falling back to a composite.

    Parameters
    ----------
    route_op : str
        ``PNO_ATTN_ROUTE`` name of the backward op (``sdpa_bwd``, ...).
    fp32 : bool
        Whether the operands are float32 (precision only affects fp32).
    precision : str
        The forward's resolved precision.
    cuda : bool, optional
        Whether the operands are on a CUDA device (route ``tensor`` only
        constrains CUDA calls).

    Returns
    -------
    precision : str
        The backward's precision.
    strict : bool
        True under route ``tensor`` on CUDA: no composite fallback.

    Raises
    ------
    ValueError
        Under route ``tensor`` with an fp32 precision that rules tensor
        cores out.
    """
    route = attention_route(route_op)
    if route == "exact":
        precision = "ieee"
    strict = cuda and route == "tensor"
    if strict and fp32 and precision != "tf32":
        raise ValueError(
            f"{route_op}: route 'tensor' runs TF32 tensor cores for float32; precision "
            f"{precision!r} needs route exact (or precision 'tf32')"
        )
    return precision, strict


def no_tensor_kernel(route_op: str) -> ValueError:
    """
    Build the error for a route-``tensor`` call the backend cannot serve.

    Parameters
    ----------
    route_op : str
        ``PNO_ATTN_ROUTE`` op name.

    Returns
    -------
    ValueError
        The error to raise.
    """
    return ValueError(
        f"{route_op}: route 'tensor': no tensor-core kernel serves this call "
        "(shape, dtype or layout); use route auto or exact"
    )
