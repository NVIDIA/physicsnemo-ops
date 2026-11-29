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

"""Unit tests for scripts/bench_extract.py (raw benchmark JSON -> chart format).

The module parses pytest-benchmark JSON, whose shape we don't control; these
tests pin the exact fields the extraction depends on so a format drift fails
here.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "bench_extract", Path(__file__).parent.parent / "bench_extract.py"
)
bench_extract = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bench_extract)


def test_pytest_median_in_milliseconds():
    doc = {
        "machine_info": {},
        "commit_info": {"id": "abc"},
        "benchmarks": [
            {
                "fullname": "bench_knn.py::bench_knn[pno-small]",
                "stats": {"median": 0.00123, "mean": 0.0013, "stddev": 1e-4, "rounds": 15},
            }
        ],
    }
    (entry,) = bench_extract.pytest_medians(doc)
    assert entry["name"] == "bench_knn.py::bench_knn[pno-small]"
    assert entry["value"] == pytest.approx(1.23)  # seconds -> ms
    assert entry["unit"] == "ms/iter"
    assert "rounds: 15" in entry["extra"]


def test_extract_rejects_other_json(tmp_path: Path):
    pybench = tmp_path / "python-cpu.json"
    pybench.write_text(json.dumps(_PYBENCH))
    assert bench_extract.extract(pybench)[0]["name"] == "f"
    unknown = tmp_path / "other.json"
    unknown.write_text("{}")
    with pytest.raises(ValueError, match="not pytest-benchmark"):
        bench_extract.extract(unknown)


def test_main_writes_custom_format_and_fails_on_empty(tmp_path: Path, monkeypatch):
    src = tmp_path / "python-gpu.json"
    src.write_text(json.dumps(_PYBENCH))
    out = tmp_path / "out"
    monkeypatch.setattr("sys.argv", ["bench_extract.py", str(src), "-o", str(out)])
    assert bench_extract.main() == 0
    payload = json.loads((out / "python-gpu.json").read_text())
    # customSmallerIsBetter schema: a flat array of {name, value, unit, extra}.
    assert [(e["name"], e["value"], e["unit"]) for e in payload] == [("f", 1000.0, "ms/iter")]

    empty = tmp_path / "python-empty.json"
    empty.write_text(json.dumps({"machine_info": {}, "benchmarks": []}))
    monkeypatch.setattr("sys.argv", ["bench_extract.py", str(empty), "-o", str(out)])
    assert bench_extract.main() == 1


_PYBENCH = {
    "machine_info": {},
    "benchmarks": [
        {"fullname": "f", "stats": {"median": 1.0, "mean": 1.0, "stddev": 0.0, "rounds": 1}}
    ],
}
