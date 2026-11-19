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

"""Generic CUDA-array frontend tests for radius_search."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.gpu


POINTS = np.array(
    [
        [-0.5, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [1.5, 0.0, 0.0],
    ],
    dtype=np.float32,
)
QUERIES = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=np.float32)


def _assert_result(indices: np.ndarray, counts: np.ndarray, max_neighbors: int) -> None:
    first_count = min(3, max_neighbors)
    assert counts.tolist() == [first_count, 1]
    first_indices = indices[0, :first_count].tolist()
    assert len(first_indices) == len(set(first_indices))
    if max_neighbors >= 3:
        assert set(first_indices) == {0, 1, 2}
    else:
        assert set(first_indices).issubset({0, 1, 2})
    assert indices[1, 0] == 3
    assert np.all(indices[0, first_count:] == 0)
    assert np.all(indices[1, 1:] == 0)


@pytest.mark.cupy
@pytest.mark.parametrize("max_neighbors", [2, 6])
def test_radius_search_cupy(max_neighbors: int) -> None:
    import cupy

    from physicsnemo_ops.cuda import radius_search

    indices, counts = radius_search(cupy.asarray(POINTS), cupy.asarray(QUERIES), 0.5, max_neighbors)
    _assert_result(cupy.asnumpy(indices), cupy.asnumpy(counts), max_neighbors)
