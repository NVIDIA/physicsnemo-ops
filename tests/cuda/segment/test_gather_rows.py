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

"""CuPy ``index_plan`` / ``gather_rows`` / the deterministic ``scatter`` sum against numpy."""

from __future__ import annotations

import numpy as np
import pytest

cupy = pytest.importorskip("cupy")
pytest.importorskip("torch")

pytestmark = [pytest.mark.gpu, pytest.mark.cupy, pytest.mark.usefixtures("deterministic")]


@pytest.mark.parametrize("with_plan", [False, True])
def test_gather_and_scatter_match_numpy(with_plan):
    from physicsnemo_ops.cuda import IndexPlan, gather_rows, index_plan, scatter

    rng = np.random.default_rng(0)
    m, e = 37, 4000
    rows = rng.standard_normal((m, 3)).astype(np.float32)
    updates = rng.standard_normal((e, 3)).astype(np.float32)
    index = rng.integers(0, m, e).astype(np.int64)
    c_index = cupy.asarray(index)
    plan = index_plan(c_index, m) if with_plan else None
    if with_plan:
        assert isinstance(plan, IndexPlan) and isinstance(plan.perm, cupy.ndarray)
        np.testing.assert_array_equal(cupy.asnumpy(plan.perm), np.argsort(index, kind="stable"))
    out = gather_rows(cupy.asarray(rows), c_index, plan)
    assert isinstance(out, cupy.ndarray)
    np.testing.assert_array_equal(cupy.asnumpy(out), rows[index])
    want = np.zeros((m, 3), np.float32)
    np.add.at(want, index, updates)
    out = scatter(cupy.asarray(updates), c_index, m, plan=plan)
    np.testing.assert_allclose(cupy.asnumpy(out), want, rtol=1e-4, atol=1e-4)
