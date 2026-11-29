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

"""Every public op has one definition in ``physicsnemo_ops.ops``, and every
frontend validates through it (see ``physicsnemo_ops/_core/registry.py``)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import physicsnemo_ops
from physicsnemo_ops import ops
from physicsnemo_ops._core.registry import OPS, OpDef

SRC = Path(physicsnemo_ops.__file__).parent
FRONTENDS = ["torch", "jax", "cuda"]


def _public_ops(frontend: str) -> list[str]:
    """The functions a frontend exports (classes such as SdfStructure are not ops)."""
    source = (SRC / frontend / "__init__.py").read_text()
    names = re.findall(r'^    "(\w+)",$', source[source.index("__all__") :], flags=re.MULTILINE)
    return [n for n in names if n[0].islower()]


def _constants() -> dict[str, str]:
    """Op name -> the constant holding its definition, e.g. ``knn`` -> ``KNN``."""
    return {value.name: const for const, value in vars(ops).items() if isinstance(value, OpDef)}


def test_every_definition_is_exported_and_is_a_public_op():
    constants = _constants()
    assert sorted(constants) == sorted(OPS), "a definition is missing from ops/__init__.py"
    exported = {name for frontend in FRONTENDS for name in _public_ops(frontend)}
    unknown = sorted(set(OPS) - exported)
    assert not unknown, f"definitions that no frontend exports: {unknown}"


@pytest.mark.parametrize("frontend", FRONTENDS)
def test_every_exported_op_has_a_definition(frontend):
    missing = [name for name in _public_ops(frontend) if name not in OPS]
    assert not missing, f"{frontend} exports ops with no definition in physicsnemo_ops.ops"


def _uses(frontend: str, method: str) -> list[str]:
    """Exported ops of a frontend whose definition's ``method`` it never calls."""
    constants = _constants()
    source = "\n".join(p.read_text() for p in sorted((SRC / frontend).rglob("*.py")))
    # A definition reaches a shared helper as an argument (``_reduce(SEGMENT_MIN, ...)``)
    # or through the CSR table; the helper then calls ``<name>.<method>(``.
    helper_calls = bool(re.search(rf"(?:\b[a-z_]+|[\])])\.{method}\(", source))
    missing = []
    for name in _public_ops(frontend):
        const = constants[name]
        direct = re.search(rf"\b{const}\.{method}\(", source)
        passed = (
            re.search(rf"[(,=]\s*{const}\s*[,)]", source)
            or re.search(rf"\b{const} if |else {const}\b", source)  # picked by a flag
            or (name.endswith("_csr") and "CSR_OPS[" in source)
        )
        if not (direct or (passed and helper_calls)):
            missing.append(name)
    return missing


@pytest.mark.parametrize("frontend", ["torch", "jax", "cuda"])
def test_every_frontend_validates_through_the_definition(frontend):
    missing = _uses(frontend, "validate")
    assert not missing, f"{frontend}: ops that never call their definition's validate"


def test_definitions_are_framework_free():
    for path in (SRC / "ops").glob("*.py"):
        source = path.read_text()
        assert not re.search(
            r"^\s*(import|from) (torch|jax|cupy|numpy)\b", source, flags=re.MULTILINE
        ), path


@pytest.mark.parametrize("frontend", FRONTENDS)
def test_frontends_have_no_contract_checks_of_their_own(frontend):
    """A frontend raises TypeError / ValueError only for what a definition
    cannot see: live devices, tensor values, routing and backend limits."""
    allowed = re.compile(
        r"device|route|backend|vmap|PNO_|differentiable|aligned|x64"  # placement, routing
        r"|out of range|outside \[|must lie in"  # checks that read tensor values
        r"|x must be 2-D"  # layout precondition of a private custom op
        r"|rewrite rules",  # the compiler pass, not an op
        re.IGNORECASE,
    )
    offenders = []
    for path in sorted((SRC / frontend).rglob("*.py")):
        lines = path.read_text().splitlines()
        for number, line in enumerate(lines, 1):
            if re.search(r"raise (TypeError|ValueError)\(", line):
                context = " ".join(lines[number - 1 : number + 4])
                if not allowed.search(context):
                    offenders.append(f"{path.relative_to(SRC)}:{number}: {line.strip()}")
    assert not offenders, "contract checks belong in physicsnemo_ops.ops:\n" + "\n".join(offenders)
