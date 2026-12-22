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
from physicsnemo_ops.torch import flare_attention
from torch import nn


def kv_projection(dim: int, depth: int) -> nn.Module:
    """K or V projection, owned by the model: one Linear or a 2-layer MLP."""
    if depth == 1:
        return nn.Linear(dim, dim)
    return nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))


class FlareBlock(nn.Module):
    """Pre-norm FLARE block: attention through n_queries learned queries, then an MLP."""

    def __init__(self, dim: int, heads: int, n_queries: int, kv_depth: int = 1):
        super().__init__()
        self.heads, self.dim_head = heads, dim // heads
        # Learned queries (1, heads, n_queries, dim_head); the leading 1 is shared by the batch.
        self.queries = nn.Parameter(torch.randn(1, heads, n_queries, self.dim_head))
        self.norm1 = nn.LayerNorm(dim)
        self.to_k = kv_projection(dim, kv_depth)
        self.to_v = kv_projection(dim, kv_depth)
        self.out = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, n_points, dim) -> keys and values (batch, n_points, heads, dim_head)
        h = self.norm1(x)
        k = self.to_k(h).unflatten(-1, (self.heads, self.dim_head))
        v = self.to_v(h).unflatten(-1, (self.heads, self.dim_head))
        # Pool the points into the queries, then every point reads them back: O(n_points).
        y = flare_attention(self.queries, k, v)
        x = x + self.out(y.flatten(-2))
        return x + self.mlp(self.norm2(x))


device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(2, 1024, 64, device=device, requires_grad=True)

for kv_depth in (1, 2):
    block = FlareBlock(dim=64, heads=4, n_queries=32, kv_depth=kv_depth).to(device)
    out = block(x)
    out.sum().backward()
    assert out.shape == x.shape and block.queries.grad is not None
