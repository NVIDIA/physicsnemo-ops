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

"""The init= accumulate-into-base variant: out = init + scattered."""

from __future__ import annotations

import numpy as np
import pytest

from support.oracles import segment_sum

pytestmark = pytest.mark.gpu

N, C, SEGMENTS = 128, 4, 16


def _numpy_case(seed=3):
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((N, C)).astype(np.float32)
    ids = rng.integers(0, SEGMENTS, N).astype(np.int64)
    base = rng.standard_normal((SEGMENTS, C)).astype(np.float32)
    expected = base.astype(np.float64) + segment_sum(data.astype(np.float64), ids, SEGMENTS)
    return data, ids, base, expected.astype(np.float32)


@pytest.mark.cupy
def test_generic_init():
    import cupy

    from physicsnemo_ops.cuda import scatter

    data, ids, base, expected = _numpy_case()
    out = scatter(cupy.asarray(data), cupy.asarray(ids), SEGMENTS, cupy.asarray(base))
    np.testing.assert_allclose(cupy.asnumpy(out), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.cupy
def test_generic_init_shape_mismatch_rejected():
    import cupy

    from physicsnemo_ops.cuda import scatter

    data, ids, _, _ = _numpy_case()
    bad = cupy.zeros((SEGMENTS + 1, C), dtype=cupy.float32)
    with pytest.raises(ValueError, match="init"):
        scatter(cupy.asarray(data), cupy.asarray(ids), SEGMENTS, bad)
