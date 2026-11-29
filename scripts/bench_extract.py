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

"""Convert raw benchmark JSON to github-action-benchmark's custom format.

Usage:
    python scripts/bench_extract.py python-gpu.json -o bench-out/

Reads pytest-benchmark JSON and writes one ``customSmallerIsBetter`` array
per input to ``<outdir>/<stem>.json``, the format
benchmark-action/github-action-benchmark charts.

Reports the MEDIAN (``stats.median``) so a single noisy repetition does not
move the result. This also puts the suites on smaller-is-better time, instead
of the ops/sec (bigger-is-better) that github-action-benchmark's built-in
pytest tool charts.

Only stdlib is used; runs under any Python >= 3.10.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def pytest_medians(doc: dict) -> list[dict]:
    """Per-benchmark median entries from a pytest-benchmark JSON document."""
    return [
        {
            "name": bench["fullname"],
            "value": bench["stats"]["median"] * 1e3,
            "unit": "ms/iter",
            "extra": (
                f"rounds: {bench['stats']['rounds']}\n"
                f"mean: {bench['stats']['mean'] * 1e3:.6g} ms\n"
                f"stddev: {bench['stats']['stddev'] * 1e3:.6g} ms"
            ),
        }
        for bench in doc.get("benchmarks", [])
    ]


def extract(path: Path) -> list[dict]:
    """Return the customSmallerIsBetter entries of a pytest-benchmark file."""
    doc = json.loads(path.read_text())
    if "machine_info" in doc or "commit_info" in doc:  # pytest-benchmark
        return pytest_medians(doc)
    raise ValueError(f"{path}: not pytest-benchmark JSON")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="raw benchmark JSON files")
    parser.add_argument("-o", "--outdir", type=Path, required=True)
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    for path in args.inputs:
        entries = extract(path)
        if not entries:
            print(f"error: {path} contains no benchmarks", file=sys.stderr)
            return 1
        out = args.outdir / path.name
        out.write_text(json.dumps(entries, indent=1) + "\n")
        print(f"{path} -> {out} ({len(entries)} benchmarks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
