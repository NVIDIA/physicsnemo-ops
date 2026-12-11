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

import torch.nn as nn

import torch
from physicsnemo_ops.torch import fused_mlp, gather_rows, knn, rms_norm, scatter


class KnnMessagePassingLayer(nn.Module):
    """Exact 3D kNN neighborhood aggregation with a 3-layer fused MLP, scatter, and residual RMSNorm."""

    def __init__(self, hidden_dim: int, k: int = 8):
        super().__init__()
        self.k = k
        # Encode (rel_pos, sq_dist) into hidden_dim for a uniform 16-aligned 3-layer fused_mlp.
        self.rel_geom_proj = nn.Linear(4, hidden_dim)
        self.edge_weights = nn.ParameterList(
            [nn.Parameter(torch.empty(hidden_dim, hidden_dim)) for _ in range(3)]
        )
        self.edge_biases = nn.ParameterList(
            [nn.Parameter(torch.zeros(hidden_dim)) for _ in range(3)]
        )
        for w in self.edge_weights:
            nn.init.kaiming_uniform_(w)
        self.norm_weight = nn.Parameter(torch.ones(hidden_dim))

    def forward(self, coords: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        # coords: (n_points, 3), features: (n_points, hidden_dim)
        n_points = coords.shape[0]

        # 1. Exact 3D k-nearest neighbors: (n_points, k)
        nbr_idx, nbr_dist = knn(coords, coords, k=self.k)
        src = nbr_idx.reshape(-1)
        dst = torch.arange(n_points, device=coords.device).repeat_interleave(self.k)

        # 2. Combine relative features and encoded relative geometry (rel_pos, sq_dist)
        rel_geom = torch.cat(
            [gather_rows(coords, src) - gather_rows(coords, dst), nbr_dist.reshape(-1, 1)],
            dim=-1,
        )
        edge_in = (
            gather_rows(features, src)
            - gather_rows(features, dst)
            + self.rel_geom_proj(rel_geom.to(features.dtype))
        )

        # 3. Compute edge messages, mean-pool onto target points, and apply residual RMSNorm
        messages = fused_mlp(
            edge_in,
            list(self.edge_weights),
            list(self.edge_biases),
            activation="silu",
        )
        agg = scatter(messages, dst, num_rows=n_points, reduce="mean")
        return rms_norm(agg, self.norm_weight, residual=features)


device = "cuda" if torch.cuda.is_available() else "cpu"
coords = torch.randn(256, 3, device=device)
features = torch.randn(256, 32, device=device, requires_grad=True)

layer = KnnMessagePassingLayer(hidden_dim=32, k=8).to(device)
compiled_layer = torch.compile(layer)

out = compiled_layer(coords, features)
out.sum().backward()
assert out.shape == features.shape and features.grad is not None
