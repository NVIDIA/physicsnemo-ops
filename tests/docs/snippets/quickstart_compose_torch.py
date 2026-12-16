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
from physicsnemo_ops.torch import gather_rows, radius_search, scatter

device = "cuda" if torch.cuda.is_available() else "cpu"


def radius_pool(coords: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
    """Pool neighbor features within radius for a single point cloud."""
    n_points, max_neighbors = coords.shape[0], 8
    nbr_idx, counts = radius_search(coords, coords, radius=0.8, max_neighbors=max_neighbors)

    # Mask out -1 padding slots so shapes stay static under vmap and torch.compile
    valid = (nbr_idx >= 0).unsqueeze(-1).to(features.dtype)
    safe_idx = nbr_idx.clamp(min=0).reshape(-1)
    gathered = gather_rows(features, safe_idx).view(n_points, max_neighbors, -1) * valid

    dst = torch.arange(n_points, device=coords.device).repeat_interleave(max_neighbors)
    summed = scatter(gathered.reshape(-1, features.shape[-1]), dst, num_rows=n_points, reduce="sum")
    return summed / counts.clamp(min=1).unsqueeze(-1).to(features.dtype)


# Batch of 4 point clouds, 64 points each, 16 channels
batch_coords = torch.randn(4, 64, 3, device=device)
batch_features = torch.randn(4, 64, 16, device=device, requires_grad=True)

# Compose torch.compile + torch.vmap + autograd backward
compiled_pool = torch.compile(torch.vmap(radius_pool))
pooled = compiled_pool(batch_coords, batch_features)
pooled.sum().backward()

assert pooled.shape == (4, 64, 16)
assert batch_features.grad is not None and batch_features.grad.shape == (4, 64, 16)
