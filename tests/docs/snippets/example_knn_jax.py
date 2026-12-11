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

import jax
import jax.numpy as jnp

from physicsnemo_ops.jax import gather_rows, knn, scatter


def knn_inverse_distance_interp(
    points: jax.Array,
    point_features: jax.Array,
    queries: jax.Array,
    k: int = 8,
    eps: float = 1e-6,
) -> jax.Array:
    """Inverse-distance-weighted kNN interpolation from reference points to queries."""
    n_queries = queries.shape[0]
    nbr_idx, nbr_dist = knn(points, queries, k=k)

    # Inverse-distance weights normalized per query
    weights = 1.0 / (nbr_dist + eps)
    weights = weights / jnp.sum(weights, axis=-1, keepdims=True)

    src = nbr_idx.reshape(-1)
    dst = jnp.repeat(jnp.arange(n_queries, dtype=jnp.int32), k)
    weighted_vals = gather_rows(point_features, src) * weights.reshape(-1, 1)
    return scatter(weighted_vals, dst, num_rows=n_queries, reduce="sum")


# Batch of 4 clouds: interpolate 128 reference points onto 64 query points
key = jax.random.PRNGKey(0)
pts = jax.random.normal(key, (4, 128, 3))
feats = jax.random.normal(jax.random.PRNGKey(1), (4, 128, 16))
qrys = jax.random.normal(jax.random.PRNGKey(2), (4, 64, 3))

interp = jax.jit(jax.vmap(knn_inverse_distance_interp))
out = interp(pts, feats, qrys)
grad_feats = jax.jit(
    jax.vmap(jax.grad(lambda p, f, q: knn_inverse_distance_interp(p, f, q).sum(), argnums=1))
)(pts, feats, qrys)

assert out.shape == (4, 64, 16) and grad_feats.shape == (4, 128, 16)
