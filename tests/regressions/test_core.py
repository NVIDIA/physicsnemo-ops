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

"""Known bugs in the package plumbing: each test fails until its bug is fixed."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

pytest.importorskip("torch")
pytestmark = pytest.mark.torch


def bug(reason):
    """Mark a test of a known bug: it must fail until the bug is fixed, then the mark goes."""
    return pytest.mark.xfail(strict=True, reason=reason)


BROKEN_BACKEND = """
import importlib.abc, sys

class Broken(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.startswith("physicsnemo_ops_backend"):
            raise ImportError("libcudart.so.13: cannot open shared object file")

sys.meta_path.insert(0, Broken())
import physicsnemo_ops.{frontend}
print("imported")
"""


@bug("physicsnemo_ops.torch loads the backend at import even when PNO_IMPL=-backend disables it")
def test_torch_imports_with_a_broken_backend_when_the_backend_is_disabled():
    env = {**os.environ, "PNO_IMPL": "-backend", "JAX_PLATFORMS": "cpu"}
    run = subprocess.run(
        [sys.executable, "-c", BROKEN_BACKEND.format(frontend="torch")],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert run.returncode == 0 and "imported" in run.stdout, run.stderr[-400:]
