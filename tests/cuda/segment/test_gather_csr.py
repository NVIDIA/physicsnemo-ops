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

"""CuPy ``segment_broadcast_csr`` against numpy."""

from __future__ import annotations

import numpy as np
import pytest

cupy = pytest.importorskip("cupy")
pytest.importorskip("torch")

pytestmark = [pytest.mark.gpu, pytest.mark.cupy]


@pytest.mark.parametrize("num_rows", [None, 300])
def test_broadcast_matches_numpy(num_rows):
    from physicsnemo_ops.cuda import gather_csr

    rng = np.random.default_rng(0)
    values = rng.standard_normal((20, 3)).astype(np.float32)
    offsets = np.concatenate([[0], np.sort(rng.integers(0, 301, 19)), [300]]).astype(np.int64)
    out = gather_csr(cupy.asarray(values), cupy.asarray(offsets), num_rows)
    assert isinstance(out, cupy.ndarray)
    np.testing.assert_array_equal(cupy.asnumpy(out), np.repeat(values, np.diff(offsets), axis=0))
