# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
Route coverage: which implementation of which op ran, on which device.

``pytest --route-report=PATH`` records every dispatch decision
(``Dispatch.select``) during the run and writes a JSON report: for each
(op, implementation, device), the number of calls and the test files that
made them. ``python -m support.route_coverage merge PATH... --check`` merges
the reports of several runs (e.g. one per ``PNO_IMPL`` mode) and fails when
a registered implementation never ran on a device it supports.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Any

import pytest

DEVICES = ("cpu", "cuda")


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--route-report",
        metavar="PATH",
        default=None,
        help="write which op implementations ran, per device, to PATH (JSON)",
    )


class _Recorder:
    def __init__(self, path: Path):
        self.path = path
        self.calls: collections.Counter[tuple[str, str, str]] = collections.Counter()
        self.files: dict[tuple[str, str, str], set[str]] = collections.defaultdict(set)
        self.current = "?"

    def install(self) -> None:
        from physicsnemo_ops._core import dispatch

        original = dispatch.Dispatch.select
        recorder = self

        def select(table, *args, **kwargs):
            impl = original(table, *args, **kwargs)
            key = (table.op, impl.name, _device(args))
            recorder.calls[key] += 1
            recorder.files[key].add(recorder.current)
            return impl

        dispatch.Dispatch.select = select

    def write(self) -> None:
        from physicsnemo_ops._core import dispatch

        # Only the package's own tables (tests may build throwaway ones).
        registered = {
            (t.op, name, dev)
            for t in dispatch.TABLES
            if t.module.startswith("physicsnemo_ops.")
            for name in t.names
            for dev in t.get(name).devices
        }
        report = {
            "registered": [list(r) for r in sorted(registered)],
            "routes": [
                {"op": op, "impl": impl, "device": dev, "calls": n, "files": sorted(self.files[k])}
                for k, n in sorted(self.calls.items())
                for op, impl, dev in [k]
            ],
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(report, indent=1))


def _device(args: tuple[Any, ...]) -> str:
    for a in args:
        device = getattr(a, "device", None)
        if device is not None:
            return str(getattr(device, "type", None) or getattr(device, "platform", device))
    return "?"


_RECORDER: _Recorder | None = None


def pytest_configure(config: pytest.Config) -> None:
    global _RECORDER
    path = config.getoption("--route-report")
    if path:
        # One file per xdist worker; merge them afterwards.
        worker = getattr(config, "workerinput", {}).get("workerid")
        target = Path(path)
        if worker:
            target = target.with_name(f"{target.stem}.{worker}{target.suffix}")
        _RECORDER = _Recorder(target)
        _RECORDER.install()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item):
    if _RECORDER is not None:
        _RECORDER.current = item.nodeid.split("::")[0]
    return (yield)


def pytest_unconfigure(config: pytest.Config) -> None:
    if _RECORDER is not None:
        _RECORDER.write()


# ------------------------------------------------------------------ merge / check


def merge(paths: list[Path]) -> dict[str, Any]:
    """Merge route reports (calls summed, files unioned, registrations unioned)."""
    registered: set[tuple[str, str, str]] = set()
    calls: collections.Counter[tuple[str, str, str]] = collections.Counter()
    files: dict[tuple[str, str, str], set[str]] = collections.defaultdict(set)
    for path in paths:
        data = json.loads(path.read_text())
        registered |= {tuple(r) for r in data["registered"]}
        for r in data["routes"]:
            key = (r["op"], r["impl"], r["device"])
            calls[key] += r["calls"]
            files[key] |= set(r["files"])
    return {"registered": registered, "calls": calls, "files": files}


def main(argv: list[str] | None = None) -> int:
    """Print a merged route table; with --check, fail on unexercised routes."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("cmd", choices=["merge"])
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--check", action="store_true", help="fail if a route never ran")
    ap.add_argument(
        "--devices", default="cpu,cuda", help="devices every route must cover (comma list)"
    )
    ap.add_argument("--skip-impls", default="", help="implementations not under test (comma list)")
    args = ap.parse_args(argv)
    paths = [
        p for arg in args.paths for p in (sorted(arg.rglob("*.json")) if arg.is_dir() else [arg])
    ]
    m = merge(paths)
    devices = [d for d in args.devices.split(",") if d]
    missing = []
    print(f"{'op':16s} {'impl':10s} " + " ".join(f"{d:>14s}" for d in devices))
    skip = set(args.skip_impls.split(","))
    for op, impl in sorted({(op, impl) for op, impl, _ in m["registered"] if impl not in skip}):
        cells = []
        for dev in devices:
            n = m["calls"].get((op, impl, dev), 0)
            nfiles = len(m["files"].get((op, impl, dev), ()))
            if (op, impl, dev) not in m["registered"]:
                cells.append(f"{'n/a':>14s}")
                continue
            cells.append(f"{n:7d} ({nfiles:2d} f)" if n else f"{'MISSING':>14s}")
            if not n:
                missing.append(f"{op}/{impl}/{dev}")
        print(f"{op:16s} {impl:10s} " + " ".join(cells))
    if args.check and missing:
        print(f"\nroutes never exercised: {', '.join(missing)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
