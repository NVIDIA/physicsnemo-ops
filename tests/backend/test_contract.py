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
The backend's Python API (``physicsnemo_ops_backend._C``) is the contract
between the frontend and the closed backend: every name the frontend calls
must exist in the installed backend, and in the type stub (``_C.pyi``) the
backend ships as its written form.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

import physicsnemo_ops
from physicsnemo_ops import _backend

pytestmark = pytest.mark.skipif(not _backend.installed(), reason="backend not installed")


def _used_names() -> dict[str, set[str]]:
    """``_C.<name>`` attribute uses in the frontend source, by name -> files."""
    root = Path(physicsnemo_ops.__file__).parent
    used: dict[str, set[str]] = {}
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "_C"
            ):
                used.setdefault(node.attr, set()).add(path.relative_to(root).as_posix())
    return used


def test_frontend_uses_only_backend_api():
    module = _backend._load()
    missing = {n: sorted(f) for n, f in _used_names().items() if not hasattr(module, n)}
    assert not missing, f"frontend calls names the backend does not export: {missing}"


def test_backend_stub_documents_what_the_frontend_uses():
    import importlib.util

    spec = importlib.util.find_spec("physicsnemo_ops_backend")
    stub = Path(next(iter(spec.submodule_search_locations))) / "_C.pyi"
    assert stub.is_file(), "the backend wheel ships no _C.pyi"
    declared = set(re.findall(r"^def (\w+)\(", stub.read_text(), re.MULTILINE)) | set(
        re.findall(r"^(\w+): ", stub.read_text(), re.MULTILINE)
    )
    undocumented = sorted(set(_used_names()) - declared)
    assert not undocumented, f"used by the frontend but missing from _C.pyi: {undocumented}"
