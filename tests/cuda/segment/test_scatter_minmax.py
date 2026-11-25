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

"""scatter min / max on CuPy arrays: rows without entries are 0."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.gpu


@pytest.mark.cupy
def test_rows_without_entries_are_zero():
    import cupy

    from physicsnemo_ops.cuda import scatter

    data = cupy.asarray(np.full((4, 1), 5.0, dtype=np.float32))
    ids = cupy.asarray(np.zeros(4, dtype=np.int64))  # everything lands in row 0
    mn = cupy.asnumpy(scatter(data, ids, 3, reduce="min"))
    mx = cupy.asnumpy(scatter(data, ids, 3, reduce="max"))
    assert mn.ravel().tolist() == [5.0, 0.0, 0.0]
    assert mx.ravel().tolist() == [5.0, 0.0, 0.0]
