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
Framework-agnostic ops with zero-copy PyTorch/JAX/CuPy frontends.

This top-level package never imports torch, jax, or cupy. Framework
frontends live in the ``physicsnemo_ops.torch``, ``physicsnemo_ops.jax``, and
``physicsnemo_ops.cuda`` subpackages and import their framework only when the
subpackage itself is imported.
"""

try:
    from ._version import __version__
except ImportError:  # sdist/editable builds before setuptools_scm runs
    __version__ = "0.0.0"

from . import _backend
from ._core.determinism import (
    are_deterministic_algorithms_enabled,
    use_deterministic_algorithms,
)

# The compiled backend is optional (the physicsnemo-ops-backend wheel); every
# op reaches it through this proxy, which honors PNO_IMPL=-backend.
_C = _backend.C

__all__ = [
    "__version__",
    "are_deterministic_algorithms_enabled",
    "use_deterministic_algorithms",
]
