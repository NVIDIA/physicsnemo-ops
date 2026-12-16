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

import jax.numpy as jnp

import jax
from physicsnemo_ops.jax import gather_rows, knn, scatter


def knn_pool(coords: jax.Array, features: jax.Array) -> jax.Array:
    """Average the k=8 nearest-neighbor features onto each point."""
    n_points, k = coords.shape[0], 8
    nbr_idx, _nbr_dist = knn(coords, coords, k=k)
    src = nbr_idx.reshape(-1)
    dst = jnp.repeat(jnp.arange(n_points, dtype=jnp.int32), k)
    return scatter(gather_rows(features, src), dst, num_rows=n_points, reduce="mean")


# Batch of 4 point clouds, 64 points each, 16 channels
batch_coords = jax.random.normal(jax.random.PRNGKey(0), (4, 64, 3))
batch_features = jax.random.normal(jax.random.PRNGKey(1), (4, 64, 16))

# Compose jax.jit + jax.vmap + jax.grad
batched_pool = jax.jit(jax.vmap(knn_pool))
pooled = batched_pool(batch_coords, batch_features)

grad_fn = jax.jit(jax.vmap(jax.grad(lambda c, f: knn_pool(c, f).sum(), argnums=1)))
grad_features = grad_fn(batch_coords, batch_features)

assert pooled.shape == (4, 64, 16)
assert grad_features.shape == (4, 64, 16)
