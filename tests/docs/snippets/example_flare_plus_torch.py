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


class FlarePlusBlock(nn.Module):
    """Pre-norm FLARE++ block: the queries are synthesized from the input, then FLARE runs."""

    def __init__(self, dim: int, heads: int, n_queries: int):
        super().__init__()
        self.heads, self.dim_head = heads, dim // heads
        shape = (1, heads, n_queries, self.dim_head)  # shared by the batch
        self.queries = nn.Parameter(torch.randn(shape))  # fixed anchor queries
        self.seeds = nn.Parameter(torch.randn(shape))  # pool the synthesis keys
        self.gate_logit = nn.Parameter(torch.zeros(heads))  # per-head gate, sigmoid(0) = 0.5
        # Learned scales of the per-head RMS norms (over dim_head) of the keys and seeds.
        self.key_norm_weight = nn.Parameter(torch.ones(self.dim_head))
        self.seed_norm_weight = nn.Parameter(torch.ones(self.dim_head))
        self.norm1 = nn.LayerNorm(dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.to_synth = nn.Linear(dim, dim)  # synthesis keys, also the synthesis values
        self.out = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, n_points, dim) -> (batch, n_points, heads, dim_head) per projection
        h = self.norm1(x)
        k, v, synth = (
            proj(h).unflatten(-1, (self.heads, self.dim_head))
            for proj in (self.to_k, self.to_v, self.to_synth)
        )
        # Q = N0(queries) + sigmoid(gate_logit) * SDPA(Na(seeds), N0(synth), N0(synth)),
        # then FLARE's pool and read-back with Q and Na(keys).
        y = flare_attention(
            self.queries,
            k,
            v,
            seeds=self.seeds,
            synth_keys=synth,
            gate_logit=self.gate_logit,
            norm="rms",
            key_norm_weight=self.key_norm_weight,
            seed_norm_weight=self.seed_norm_weight,
        )
        x = x + self.out(y.flatten(-2))
        return x + self.mlp(self.norm2(x))


device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(2, 1024, 64, device=device, requires_grad=True)

block = FlarePlusBlock(dim=64, heads=4, n_queries=32).to(device)
out = block(x)
out.sum().backward()
assert out.shape == x.shape
assert block.seeds.grad is not None and block.gate_logit.grad is not None
