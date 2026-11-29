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

"""Import smoke tests — must pass on machines with no GPU and no frameworks."""


def test_import_top_level() -> None:
    import physicsnemo_ops

    assert physicsnemo_ops.__version__


def test_backend_loads_when_installed() -> None:
    import pytest

    from physicsnemo_ops import _backend

    if not _backend.enabled():
        pytest.skip("backend not installed or disabled")
    from physicsnemo_ops import _C

    # No GPU required: device_count() returns 0 when the driver is absent.
    assert _C.device_count() >= 0


def test_no_framework_imports_leak() -> None:
    # Subprocess: the current process may already have frameworks imported
    # from other test files.
    import subprocess
    import sys

    code = (
        "import sys\n"
        "import physicsnemo_ops\n"
        "import physicsnemo_ops.ops\n"
        "import physicsnemo_ops.cuda\n"
        "leaked = [m for m in ('torch', 'jax', 'cupy') if m in sys.modules]\n"
        "assert not leaked, f'top-level import pulled in {leaked}'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
