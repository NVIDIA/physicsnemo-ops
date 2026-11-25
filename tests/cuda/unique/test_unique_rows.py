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

"""unique_rows / lookup_rows on CuPy arrays: np.unique parity, the inverse
map, and lookup of every row."""

from __future__ import annotations

import numpy as np
import pytest


def make_rows(n, c, bound, dtype=np.int64, seed=3):
    return np.random.default_rng(seed).integers(0, bound, (n, c)).astype(dtype)


@pytest.mark.gpu
@pytest.mark.cupy
class TestCupy:
    def test_unique_and_lookup(self):
        import cupy

        from physicsnemo_ops.cuda import lookup_rows, unique_rows

        rows_np = make_rows(30_000, 2, 400, np.int32)
        ru = np.unique(rows_np, axis=0)
        u, inv, _cnt, nu = unique_rows(
            cupy.asarray(rows_np), 400, return_inverse=True, return_counts=True
        )
        k = int(nu)
        assert nu.shape == ()
        trimmed = unique_rows(cupy.asarray(rows_np), 400, trim=True)
        np.testing.assert_array_equal(cupy.asnumpy(trimmed), ru)
        assert k == ru.shape[0]
        np.testing.assert_array_equal(cupy.asnumpy(u)[:k], ru)
        np.testing.assert_array_equal(cupy.asnumpy(u)[cupy.asnumpy(inv)], rows_np)
        idx = lookup_rows(cupy.asarray(ru), cupy.asarray(rows_np), 400)
        np.testing.assert_array_equal(cupy.asnumpy(u)[cupy.asnumpy(idx)], rows_np)
