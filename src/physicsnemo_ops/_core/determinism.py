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
The opt-in switch for deterministic algorithms, shared by every frontend.

Ops default to their fastest algorithm. Where that algorithm is not bitwise
reproducible run to run (today: ``scatter`` with ``reduce="sum"`` or
``"mean"`` on floating-point data, and the gradient of ``gather_rows``), the
switch selects a fixed-order one instead. Ops that are reproducible at no
cost ignore it.
"""

from __future__ import annotations

import os

#: Environment variable that turns the switch on at import (``1``).
DETERMINISTIC_ENV = "PNO_DETERMINISTIC"

_enabled = os.environ.get(DETERMINISTIC_ENV, "") == "1"


def use_deterministic_algorithms(mode: bool) -> None:
    """
    Choose between the fastest algorithms and bitwise-reproducible ones.

    Parameters
    ----------
    mode : bool
        True to make every op reproducible run to run at fixed shapes;
        False (the default, unless ``PNO_DETERMINISTIC=1``) to let ops use
        faster algorithms that are not.

    Notes
    -----
    The torch frontend also honours ``torch.use_deterministic_algorithms``.
    JAX reads the switch when a function is traced: a jitted function keeps
    the mode it was compiled with.
    """
    global _enabled
    _enabled = bool(mode)


def are_deterministic_algorithms_enabled() -> bool:
    """
    Report whether the deterministic switch is on.

    Returns
    -------
    bool
        The mode set by :func:`use_deterministic_algorithms` (or
        ``PNO_DETERMINISTIC=1``).
    """
    return _enabled
