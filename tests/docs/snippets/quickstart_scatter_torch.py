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

import torch
from physicsnemo_ops.torch import scatter

device = "cuda" if torch.cuda.is_available() else "cpu"

# 6 edge messages of width 4, mapped onto 3 target nodes
values = torch.randn(6, 4, device=device, requires_grad=True)
index = torch.tensor([0, 2, 0, 1, 2, 0], dtype=torch.int64, device=device)

node_sum = scatter(values, index, num_rows=3, reduce="sum")
assert node_sum.shape == (3, 4)

# Full autograd support
node_sum.sum().backward()
assert values.grad is not None and values.grad.shape == (6, 4)
