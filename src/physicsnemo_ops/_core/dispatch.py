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
Choose which implementation of an op runs a call.

An op such as ``knn`` can be written more than once: by the compiled
``backend``, as a ``triton`` kernel, and in ``native`` framework code (plain
torch). All of them compute the same thing. This module picks one per call.
The torch frontend uses it; the JAX frontend chooses between the backend and
jnp code on its own.

Example. The torch ``knn`` registers three implementations::

    knn_impls = Dispatch("knn")

    @knn_impls.register("backend", priority=30, supports=backend_is_installed)
    def _backend_impl(points, queries, k): ...

    @knn_impls.register("triton", priority=20, supports=on_cuda_with_triton)
    def _triton_impl(points, queries, k): ...

    @knn_impls.register("native", priority=10)       # no check: always able
    def _native_impl(points, queries, k): ...

    indices, dists = knn_impls(points, queries, k)   # runs one of the three

For each call, the table asks every implementation "can you run this call?"
(its ``supports`` function, given the call's arguments) and runs the
highest-priority one that says yes:

==========================  =========================================
the call                    runs
==========================  =========================================
backend installed           ``backend`` (priority 30)
no backend, CUDA tensors    ``triton`` (20): ``backend`` said no
no backend, CPU tensors     ``native`` (10): the other two said no
==========================  =========================================

So ``priority`` is the order of preference, and ``supports`` is only a yes/no
answer for one call. If nothing says yes, the call raises
:class:`NoImplementation`. Implementations with equal priority are tried in
the order they were registered.

``PNO_IMPL`` changes the choice. It is read on every call and takes
comma-separated items:

* ``native`` -- try this implementation first in every op that has it;
* ``-backend`` -- never use this implementation, in any op;
* ``knn=triton`` -- use exactly this implementation for this op, even if
  ``-triton`` is also given. If it cannot run the call, the call raises; it
  does not fall back.

Names are not checked against what exists: an item naming an unknown
implementation or op has no effect.

Rules every implementation follows (the conformance tests check them):

1. Same answers. Any implementation of an op can replace any other: same
   results (within the op's tolerance), output shapes, dtypes, and saved
   state for autograd. This is why it is safe to run whichever one is picked.
2. ``supports`` looks only at static facts: device, dtype, shapes, installed
   packages, environment. It never reads tensor values or waits for the GPU,
   because it also runs while torch.compile is tracing.
3. ``inline=True`` marks framework code a compiler may trace through
   (torch.compile inlines it instead of calling the opaque op).

This module is framework-free.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

#: Environment variable overriding implementation choice.
IMPL_ENV = "PNO_IMPL"


class NoImplementation(RuntimeError):
    """No implementation of an op can serve a call (or a forced one cannot)."""


@dataclass(frozen=True)
class Impl:
    """
    One registered implementation of an op.

    Attributes
    ----------
    name : str
        ``backend``, ``triton`` or ``native`` (any identifier works).
    priority : int
        Higher runs first.
    fn : Callable
        The implementation; takes the op's validated arguments.
    supports : Callable
        Per-call eligibility check: takes the same arguments as ``fn`` and
        returns whether ``fn`` can serve this call. Static facts only.
    inline : bool
        Whether ``fn`` is framework code a compiler may trace through.
    devices : tuple of str
        Device types it can serve (``cpu``, ``cuda``). Not used to choose an
        implementation (``supports`` does that); tests use it to know which
        routes must be exercised.
    """

    name: str
    priority: int
    fn: Callable[..., Any]
    supports: Callable[..., bool]
    inline: bool = False
    devices: tuple[str, ...] = ("cpu", "cuda")


@dataclass(frozen=True)
class Override:
    """
    Parsed ``PNO_IMPL``.

    Attributes
    ----------
    prefer : tuple of str
        Implementations preferred in every op that has them, in order.
    exclude : frozenset of str
        Implementations never used.
    force : tuple of (str, str)
        ``(op name, implementation)`` pairs: the only implementation allowed
        for that op.
    """

    prefer: tuple[str, ...] = ()
    exclude: frozenset[str] = frozenset()
    force: tuple[tuple[str, str], ...] = ()


def parse_override(value: str) -> Override:
    """
    Parse a ``PNO_IMPL`` value.

    Parameters
    ----------
    value : str
        Comma-separated ``name``, ``-name`` and ``op=name`` items.

    Returns
    -------
    Override
        The parsed override.

    Raises
    ------
    ValueError
        On an empty name or an op forced twice.
    """
    prefer: list[str] = []
    exclude: set[str] = set()
    force: dict[str, str] = {}
    for raw in value.split(","):
        item = raw.strip()
        if not item:
            continue
        if "=" in item:
            op, _, name = (s.strip() for s in item.partition("="))
            if not op or not name:
                raise ValueError(f"{IMPL_ENV}: bad item {item!r} (expected op=name)")
            if op in force:
                raise ValueError(f"{IMPL_ENV}: op {op!r} given more than once")
            force[op] = name
        elif item.startswith("-"):
            name = item[1:].strip()
            if not name:
                raise ValueError(f"{IMPL_ENV}: bad item {item!r}")
            exclude.add(name)
        else:
            prefer.append(item)
    return Override(tuple(prefer), frozenset(exclude), tuple(sorted(force.items())))


# The last value seen and its parse. A plain global, not functools.cache:
# torch.compile traces this and reads a global as a constant.
_last: tuple[str, Override] = ("", Override())


def override() -> Override:
    """
    Return the current ``PNO_IMPL`` override.

    Returns
    -------
    Override
        Parsed from the environment (re-parsed only when the value changes).
    """
    global _last
    value = os.environ.get(IMPL_ENV, "")
    if value != _last[0]:
        _last = (value, parse_override(value))
    return _last[1]


def excluded(name: str) -> bool:
    """
    Report whether ``PNO_IMPL`` excludes an implementation everywhere.

    Parameters
    ----------
    name : str
        Implementation name.

    Returns
    -------
    bool
        Whether ``-name`` is in ``PNO_IMPL``.
    """
    return name in override().exclude


def _always(*_args: Any, **_kwargs: Any) -> bool:
    """
    Support every call (the default ``supports`` predicate).

    Parameters
    ----------
    *_args, **_kwargs : Any
        Ignored.

    Returns
    -------
    bool
        Always True.
    """
    return True


#: Every Dispatch table created (tests enumerate them).
TABLES: list[Dispatch] = []


class Dispatch:
    """
    The implementations of one op: a call runs the highest-priority one that supports it.

    Parameters
    ----------
    op : str
        Op name, as used in ``PNO_IMPL`` (``op=name``) and errors.
    """

    def __init__(self, op: str):
        self.op = op
        self._impls: dict[str, Impl] = {}
        # The defining module (route-coverage tooling counts only the package's tables).
        self.module = sys._getframe(1).f_globals.get("__name__", "")
        TABLES.append(self)

    def register(
        self,
        name: str,
        *,
        priority: int,
        supports: Callable[..., bool] | None = None,
        inline: bool = False,
        devices: tuple[str, ...] = ("cpu", "cuda"),
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """
        Register an implementation (decorator).

        Parameters
        ----------
        name : str
            Implementation name, unique within the op.
        priority : int
            Higher runs first.
        supports : Callable or None, optional
            Per-call eligibility check over the call's arguments (static
            facts only); None means the implementation serves every call.
        inline : bool, optional
            Whether a compiler may trace through the implementation.
        devices : tuple of str, optional
            Device types it can serve (for tests; ``supports`` decides calls).

        Returns
        -------
        Callable
            Decorator registering and returning ``fn`` unchanged.
        """

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            """
            Register ``fn`` under ``name``.

            Parameters
            ----------
            fn : Callable
                The implementation.

            Returns
            -------
            Callable
                ``fn``, unchanged.
            """
            if name in self._impls:
                raise ValueError(f"{self.op}: implementation {name!r} registered twice")
            self._impls[name] = Impl(name, priority, fn, supports or _always, inline, devices)
            return fn

        return decorator

    @property
    def names(self) -> list[str]:
        """
        List the registered implementation names, highest priority first.

        Returns
        -------
        list of str
            The names.
        """
        return [i.name for i in sorted(self._impls.values(), key=lambda i: -i.priority)]

    def get(self, name: str) -> Impl:
        """
        Return one implementation by name.

        Parameters
        ----------
        name : str
            Implementation name.

        Returns
        -------
        Impl
            The implementation.

        Raises
        ------
        NoImplementation
            If the op has no implementation of that name.
        """
        try:
            return self._impls[name]
        except KeyError:
            raise NoImplementation(
                f"{self.op}: no implementation {name!r} (has: {', '.join(self.names)})"
            ) from None

    def candidates(self, *args: Any, **kwargs: Any) -> list[Impl]:
        """
        List the implementations eligible for a call, in the order tried.

        Parameters
        ----------
        *args, **kwargs : Any
            The op's (validated) arguments.

        Returns
        -------
        list of Impl
            Allowed by ``PNO_IMPL`` and supporting the call; preferred ones
            first, then by priority.

        Raises
        ------
        NoImplementation
            If ``PNO_IMPL`` forces an implementation the op does not have.
        """
        ov = override()
        forced = dict(ov.force).get(self.op)
        if forced is not None:
            pool = [self.get(forced)]
        else:
            pool = [i for i in self._impls.values() if i.name not in ov.exclude]
            rank = {name: n for n, name in enumerate(ov.prefer)}
            pool.sort(key=lambda i: (rank.get(i.name, len(rank)), -i.priority))
        return [i for i in pool if i.supports(*args, **kwargs)]

    def select(self, *args: Any, **kwargs: Any) -> Impl:
        """
        Choose the implementation for a call.

        Parameters
        ----------
        *args, **kwargs : Any
            The op's (validated) arguments.

        Returns
        -------
        Impl
            The first candidate.

        Raises
        ------
        NoImplementation
            If no allowed implementation supports the call, or ``PNO_IMPL``
            forces one the op does not have.
        """
        found = self.candidates(*args, **kwargs)
        if found:
            return found[0]
        forced = dict(override().force).get(self.op)
        why = f"forced {forced!r} does not" if forced else "no allowed implementation can"
        raise NoImplementation(
            f"{self.op}: {why} serve this call ({IMPL_ENV}={os.environ.get(IMPL_ENV, '')!r}; "
            f"implementations: {', '.join(self.names)})"
        )

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """
        Run the selected implementation.

        Parameters
        ----------
        *args, **kwargs : Any
            The op's (validated) arguments.

        Returns
        -------
        Any
            The implementation's result.
        """
        return self.select(*args, **kwargs).fn(*args, **kwargs)
