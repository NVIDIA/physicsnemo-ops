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
from physicsnemo_ops.torch import fused_mlp, gather_rows, radius_search, rms_norm, scatter


class RadiusMessagePassingLayer(nn.Module):
    """Radius-graph message passing with a 3-layer fused MLP, scatter, and residual RMSNorm."""

    def __init__(self, hidden_dim: int, radius: float, max_neighbors: int = 16):
        super().__init__()
        self.radius = radius
        self.max_neighbors = max_neighbors

        # Encode 3D relative positions into hidden_dim so the 3-layer fused_mlp
        # runs with uniform 16-aligned width (hidden_dim -> hidden_dim -> hidden_dim -> hidden_dim).
        self.rel_pos_proj = nn.Linear(3, hidden_dim)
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

        # 1. Find up to max_neighbors points within radius; unused slots are -1
        nbr_idx, _counts = radius_search(
            coords, coords, radius=self.radius, max_neighbors=self.max_neighbors
        )
        valid = nbr_idx >= 0
        dst = torch.arange(n_points, device=coords.device).unsqueeze(1).expand_as(nbr_idx)[valid]
        src = nbr_idx[valid]

        # 2. Combine relative features and encoded relative coordinates
        rel_pos = gather_rows(coords, src) - gather_rows(coords, dst)
        edge_in = (
            gather_rows(features, src)
            - gather_rows(features, dst)
            + self.rel_pos_proj(rel_pos.to(features.dtype))
        )

        # 3. Compute edge messages in a single 3-layer fused_mlp call
        messages = fused_mlp(
            edge_in,
            list(self.edge_weights),
            list(self.edge_biases),
            activation="silu",
        )

        # 4. Aggregate onto destination nodes and apply fused residual RMSNorm
        agg = scatter(messages, dst, num_rows=n_points, reduce="mean")
        return rms_norm(agg, self.norm_weight, residual=features)


device = "cuda" if torch.cuda.is_available() else "cpu"
coords = torch.randn(128, 3, device=device)
features = torch.randn(128, 32, device=device, requires_grad=True)
layer = RadiusMessagePassingLayer(hidden_dim=32, radius=1.2, max_neighbors=8).to(device)
out = layer(coords, features)
out.sum().backward()
assert out.shape == features.shape and features.grad is not None
