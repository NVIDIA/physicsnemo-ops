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

"""PNO_IMPL parsing and priority selection (physicsnemo_ops/_core/dispatch.py)."""

from __future__ import annotations

import pytest

from physicsnemo_ops._core.dispatch import IMPL_ENV, Dispatch, NoImplementation, parse_override


@pytest.fixture
def table():
    t = Dispatch("toy")
    t.register("fast", priority=30, supports=lambda x: x > 0)(lambda x: f"fast{x}")
    t.register("mid", priority=20)(lambda x: f"mid{x}")
    t.register("slow", priority=10)(lambda x: f"slow{x}")
    return t


def test_parse():
    ov = parse_override(" native , -backend,knn=triton ,, ")
    assert ov.prefer == ("native",)
    assert ov.exclude == {"backend"}
    assert dict(ov.force) == {"knn": "triton"}
    assert parse_override("") == parse_override(" , ")
    assert parse_override("- backend") == parse_override("-backend")


@pytest.mark.parametrize("bad", ["knn=", "=native", "-", "knn=a,knn=b"])
def test_parse_errors(bad):
    with pytest.raises(ValueError, match=IMPL_ENV):
        parse_override(bad)


def test_priority_and_supports(table, monkeypatch):
    monkeypatch.delenv(IMPL_ENV, raising=False)
    assert table(1) == "fast1"
    assert table(0) == "mid0"  # fast declines
    assert table.names == ["fast", "mid", "slow"]


def test_prefer_exclude_force(table, monkeypatch):
    monkeypatch.setenv(IMPL_ENV, "slow")
    assert table(1) == "slow1"
    monkeypatch.setenv(IMPL_ENV, "-fast,-mid")
    assert table(1) == "slow1"
    monkeypatch.setenv(IMPL_ENV, "missing")  # preferring an absent impl is harmless
    assert table(1) == "fast1"
    monkeypatch.setenv(IMPL_ENV, "toy=mid")
    assert table(1) == "mid1"
    monkeypatch.setenv(IMPL_ENV, "other=slow")  # other ops are unaffected
    assert table(1) == "fast1"


def test_forced_never_falls_back(table, monkeypatch):
    monkeypatch.setenv(IMPL_ENV, "toy=fast")
    with pytest.raises(NoImplementation, match="forced 'fast'"):
        table(0)
    monkeypatch.setenv(IMPL_ENV, "toy=nope")
    with pytest.raises(NoImplementation, match="no implementation 'nope'"):
        table(1)
    monkeypatch.setenv(IMPL_ENV, "-fast,-mid,-slow")
    with pytest.raises(NoImplementation, match="no allowed implementation"):
        table(1)


def test_duplicate_registration(table):
    with pytest.raises(ValueError, match="registered twice"):
        table.register("fast", priority=1)(lambda x: x)
