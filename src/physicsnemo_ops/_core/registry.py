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
Lightweight op registry.

Every public op has exactly one `OpDef` in ``physicsnemo_ops.ops``: the
framework-free definition of its contract. Every frontend (torch, JAX, the
generic CUDA one) validates its calls through ``OpDef.validate`` and takes
output shapes and dtypes from ``OpDef.abstract_eval``, passing `ArraySpec`
descriptions of its arrays. A frontend adds only what is specific to its
framework (layout normalisation, autograd, tracing); it never re-states the
contract. ``tests/test_op_definitions.py`` enforces this.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .dtypes import DType


@dataclass(frozen=True)
class OpDef:
    """
    Declarative definition of one op, consumed by every frontend.

    Attributes
    ----------
    name : str
        Unique op name, used as the key in the `OPS` registry.
    data_dtypes : tuple[DType, ...]
        Dtypes supported for data tensors.
    index_dtypes : tuple[DType, ...]
        Dtypes supported for index tensors.
    abstract_eval : Callable
        Maps input shapes/dtypes to one ``(output shape, output dtype)`` pair
        or a tuple of such pairs for a multiple-result op. The signature is
        op-specific, mirrored by torch's ``register_fake`` and JAX's
        ``ShapeDtypeStruct``.
    validate : Callable
        Raises ``TypeError``/``ValueError`` on invalid arguments; the
        signature is op-specific.
    workspace_bytes : Callable or None
        Bytes of caller-allocated scratch, or ``None`` when the op needs
        none.
    notes : str
        Free-form documentation; excluded from equality comparisons.
    """

    name: str
    data_dtypes: tuple[DType, ...]
    index_dtypes: tuple[DType, ...]
    # Signature and result arity are op-specific, mirrored by torch's
    # register_fake and JAX's ShapeDtypeStruct.
    abstract_eval: Callable[..., Any]
    # Raises TypeError/ValueError on invalid arguments; signature is op-specific.
    validate: Callable[..., None]
    # Bytes of caller-allocated scratch, or None when the op needs none.
    workspace_bytes: Callable[..., int] | None = None
    notes: str = field(default="", compare=False)


OPS: dict[str, OpDef] = {}


def register(op: OpDef) -> OpDef:
    """
    Register an op definition in the global `OPS` table.

    Parameters
    ----------
    op : OpDef
        The definition to register under ``op.name``.

    Returns
    -------
    OpDef
        The same definition, so ``register`` can wrap construction.

    Raises
    ------
    ValueError
        If an op with the same name is already registered.
    """
    if op.name in OPS:
        raise ValueError(f"op {op.name!r} is already registered")
    OPS[op.name] = op
    return op
