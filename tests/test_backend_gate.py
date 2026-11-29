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

"""The single gate to the optional compiled backend (physicsnemo_ops/_backend.py)."""

from __future__ import annotations

import subprocess
import sys

import pytest

from physicsnemo_ops import _backend
from physicsnemo_ops._core.dispatch import IMPL_ENV

pytestmark = pytest.mark.skipif(not _backend.installed(), reason="backend not installed")


def _run(code: str, **env: str) -> str:
    import os

    full = {k: v for k, v in os.environ.items() if k != IMPL_ENV}
    full.update(env)
    out = subprocess.run(
        [sys.executable, "-c", code], env=full, capture_output=True, text=True, check=True
    )
    return out.stdout.strip()


def test_enabled_when_installed(monkeypatch):
    monkeypatch.delenv(IMPL_ENV, raising=False)
    from physicsnemo_ops import _C

    assert _backend.enabled()
    assert _C.device_count() >= 0


@pytest.mark.parametrize("value", ["-backend", "native, -backend", "knn=native,-backend"])
def test_env_disables_in_process(monkeypatch, value):
    from physicsnemo_ops import _C

    monkeypatch.setenv(IMPL_ENV, value)
    assert not _backend.enabled() and _backend.installed()
    with pytest.raises(_backend.BackendUnavailable, match=IMPL_ENV):
        _C.device_count()
    monkeypatch.setenv(IMPL_ENV, "native")  # preferring another impl is not disabling
    assert _backend.enabled()


def test_every_frontend_imports_with_backend_disabled():
    # Nothing may touch the backend at import time.
    code = (
        "import physicsnemo_ops.ops, physicsnemo_ops.torch, physicsnemo_ops.jax, "
        "physicsnemo_ops.cuda\n"
        "from physicsnemo_ops import _backend\n"
        "print(_backend.enabled())\n"
    )
    assert _run(code, **{IMPL_ENV: "-backend"}) == "False"


def test_jax_registers_no_ffi_targets_when_disabled():
    pytest.importorskip("jax")
    code = "import physicsnemo_ops.jax as j\nprint(len(j._registrations))\n"
    assert _run(code, **{IMPL_ENV: "-backend"}) == "0"
    assert int(_run(code)) > 0


def test_only_the_gate_imports_the_backend():
    # The single path: no other module names physicsnemo_ops_backend.
    from pathlib import Path

    import physicsnemo_ops

    root = Path(physicsnemo_ops.__file__).parent
    offenders = [
        p.relative_to(root).as_posix()
        for p in root.rglob("*.py")
        if p.name != "_backend.py" and "physicsnemo_ops_backend" in p.read_text()
    ]
    assert offenders == []
