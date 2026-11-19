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
The single gate to the optional compiled backend.

The compiled backend is the separate ``physicsnemo-ops-backend`` wheel
(``physicsnemo_ops_backend._C``). This package is pure Python: every op asks
:func:`enabled` at call time and dispatches to the backend when it is, else
to another implementation (``_core/dispatch.py``). Nothing else may import
the backend; the rest of the package reaches it through
``physicsnemo_ops._C`` (the :data:`C` proxy).

``PNO_IMPL=-backend`` turns it off even when installed (tests compare
implementations this way). The variable is read on every call, so tests can
flip it in-process.
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any

from ._core.dispatch import IMPL_ENV, excluded

#: The implementation name the backend registers under in every op.
NAME = "backend"


class BackendUnavailable(ImportError):
    """Raised when an op needs the compiled backend and it is not in use."""


_UNSET: Any = object()
_module: ModuleType | None = _UNSET


def _load() -> ModuleType | None:
    """
    Import the backend's extension (once; later calls read a module global).

    A plain global, not ``functools.cache``: torch.compile traces the
    ``supports`` checks that call this, and reads a global as a constant.
    The framework frontends call it at import, so tracing never imports.

    Returns
    -------
    module or None
        ``physicsnemo_ops_backend._C``, or None when it is not installed.

    Raises
    ------
    ImportError
        When the backend is installed but its extension fails to load.
    """
    global _module
    if _module is _UNSET:
        try:
            _module = importlib.import_module("physicsnemo_ops_backend._C")
        except ModuleNotFoundError as exc:
            if exc.name not in ("physicsnemo_ops_backend", "physicsnemo_ops_backend._C"):
                raise
            _module = None
    return _module


def disabled() -> bool:
    """
    Report whether ``PNO_IMPL`` excludes the backend (``-backend``).

    Returns
    -------
    bool
        Whether the backend is excluded everywhere.
    """
    return excluded(NAME)


def installed() -> bool:
    """
    Report whether the backend is installed and loads.

    Returns
    -------
    bool
        Whether ``physicsnemo_ops_backend._C`` imports.
    """
    return _load() is not None


def enabled() -> bool:
    """
    Report whether ops dispatch to the backend.

    Returns
    -------
    bool
        Installed and not disabled.
    """
    return not disabled() and installed()


def module() -> ModuleType:
    """
    Return the backend extension.

    Returns
    -------
    module
        ``physicsnemo_ops_backend._C``.

    Raises
    ------
    BackendUnavailable
        When the backend is disabled or not installed.
    """
    if disabled():
        raise BackendUnavailable(
            f"physicsnemo_ops: the compiled backend is disabled ({IMPL_ENV}=-{NAME})"
        )
    mod = _load()
    if mod is None:
        raise BackendUnavailable(
            "physicsnemo_ops: this op needs the compiled backend, which is not "
            "installed (physicsnemo-ops-backend)"
        )
    return mod


class _BackendProxy:
    """``physicsnemo_ops._C``: attribute access resolves through :func:`module`."""

    def __getattr__(self, name: str) -> Any:
        """
        Look up a backend entry point.

        Parameters
        ----------
        name : str
            Attribute of ``physicsnemo_ops_backend._C``.

        Returns
        -------
        Any
            The attribute.
        """
        return getattr(module(), name)

    def __repr__(self) -> str:
        """
        Describe the gate's state.

        Returns
        -------
        str
            A one-line description.
        """
        state = "enabled" if enabled() else ("disabled" if disabled() else "not installed")
        return f"<physicsnemo_ops backend proxy ({state})>"


#: The proxy every op imports as ``from physicsnemo_ops import _C``.
C = _BackendProxy()
