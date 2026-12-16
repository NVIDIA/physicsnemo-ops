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

import cupy as cp

from physicsnemo_ops.cuda import scatter

values = cp.ones((6, 4), dtype=cp.float32)
index = cp.array([0, 2, 0, 1, 2, 0], dtype=cp.int32)

node_sum = scatter(values, index, num_rows=3, reduce="sum")
assert isinstance(node_sum, cp.ndarray) and node_sum.shape == (3, 4)
