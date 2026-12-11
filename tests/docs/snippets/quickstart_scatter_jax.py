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
from physicsnemo_ops.jax import scatter

values = jnp.ones((6, 4), dtype=jnp.float32)
index = jnp.array([0, 2, 0, 1, 2, 0], dtype=jnp.int32)


@jax.jit
def loss_fn(v):
    return scatter(v, index, num_rows=3, reduce="sum").sum()


loss = loss_fn(values)
grad = jax.grad(loss_fn)(values)
assert grad.shape == (6, 4)
