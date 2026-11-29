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

"""Shared fixtures: capability detection, marker-driven skips, numpy reference.

Every test runs everywhere: on a machine with no GPU and no frameworks, tests
skip with a clear reason. Set PNO_REQUIRE_GPU=1 (CI does) to turn "no GPU" into
a hard failure instead of a silent all-skip.
"""

from __future__ import annotations

import importlib.util
import os

import pytest

from physicsnemo_ops import _backend

pytest_plugins = ["support.route_coverage"]

# JAX otherwise reserves 75% of the device on first use for the whole session,
# starving the torch/CuPy tests that run after the JAX ones in this process.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def pytest_configure(config):
    """Split the CPU cores between xdist workers (each would use all of them)."""
    workers = int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1"))
    if workers > 1 and _has_module("torch"):
        import torch

        torch.set_num_threads(max(1, (os.cpu_count() or 1) // workers))


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


HAS_TORCH = _has_module("torch")
HAS_JAX = _has_module("jax")
HAS_CUPY = _has_module("cupy")


def _gpu_available() -> bool:
    from physicsnemo_ops import _backend

    if _backend.enabled():
        return _backend.module().device_count() > 0
    if HAS_TORCH:
        import torch

        return torch.cuda.is_available()
    return False


HAS_GPU = _gpu_available()


# Without the backend (not installed, or PNO_IMPL=-backend) an op that has no
# other implementation raises BackendUnavailable: report it as a skip so any
# real failure stands out. With the backend in use the error is a genuine failure.
@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item):
    try:
        return (yield)
    except Exception as exc:  # noqa: BLE001 (re-raised unless BackendUnavailable)
        _skip_without_backend(exc)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    try:
        return (yield)
    except Exception as exc:  # noqa: BLE001 (re-raised unless BackendUnavailable)
        _skip_without_backend(exc)


def _skip_without_backend(exc: BaseException) -> None:
    # Also through wrappers (e.g. torch opcheck re-raises with a cause).
    cause: BaseException | None = exc
    while cause is not None and not isinstance(cause, _backend.BackendUnavailable):
        cause = cause.__cause__ or cause.__context__
    if cause is None or _backend.enabled():
        raise exc
    pytest.skip(f"no implementation without the backend ({cause})")


def _reload_backend_env() -> None:
    """Re-read the backend's cached PNO_* knobs (they only exist in the backend)."""
    if _backend.enabled():
        _backend.module().reload_env_config()


if os.environ.get("PNO_REQUIRE_GPU") == "1" and not HAS_GPU:
    raise pytest.UsageError(
        "PNO_REQUIRE_GPU=1 but no CUDA device is visible — refusing to silently skip the GPU suite"
    )

_SKIPS = {
    "gpu": (HAS_GPU, "no CUDA device"),
    "torch": (HAS_TORCH, "torch not installed"),
    "jax": (HAS_JAX, "jax not installed"),
    "cupy": (HAS_CUPY, "cupy not installed"),
}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        for marker, (available, reason) in _SKIPS.items():
            if marker in item.keywords and not available:
                item.add_marker(pytest.mark.skip(reason=reason))


_ROUTE_VARS = ("PNO_ATTN_ROUTE",)


@pytest.fixture
def deterministic():
    """Turn ``physicsnemo_ops.use_deterministic_algorithms`` on for one test."""
    import physicsnemo_ops

    before = physicsnemo_ops.are_deterministic_algorithms_enabled()
    physicsnemo_ops.use_deterministic_algorithms(True)
    yield
    physicsnemo_ops.use_deterministic_algorithms(before)


@pytest.fixture
def attn_route_env():
    """Set attention routing env vars and re-parse the cached route table.

    Usage: ``attn_route_env(PNO_ATTN_ROUTE="sdpa=exact")``; None unsets. The
    env and the table are restored at teardown.
    """
    if not _backend.enabled():
        pytest.skip("attention routes need the backend")
    saved = {k: os.environ.get(k) for k in _ROUTE_VARS}

    def set_env(**values):
        for key, value in values.items():
            assert key in _ROUTE_VARS, key
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        _reload_backend_env()

    yield set_env
    for key, value in saved.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    _reload_backend_env()
