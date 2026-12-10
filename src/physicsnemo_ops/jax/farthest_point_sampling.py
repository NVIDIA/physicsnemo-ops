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

"""JAX frontend for greedy farthest-point sampling (forward-only)."""

from __future__ import annotations

import math

import jax.numpy as jnp
from jaxtyping import Float, Int

import jax
from physicsnemo_ops.ops.farthest_point_sampling import FARTHEST_POINT_SAMPLING

from ._spec import spec


def _sample_cloud(points: jax.Array, num_samples: int, start: jax.Array) -> jax.Array:
    """
    Sample one cloud: one pass over all points per sample.

    Parameters
    ----------
    points : jax.Array
        ``[N, D]`` float32.
    num_samples : int
        Samples to take.
    start : jax.Array
        Scalar int32/int64 initial point index.

    Returns
    -------
    jax.Array
        ``[num_samples]`` int32 indices.
    """

    def step(i, state):
        """
        Take sample ``i``.

        Parameters
        ----------
        i : jax.Array
            Sample number, from 1.
        state : tuple of jax.Array
            ``(selected [num_samples], min_dist [N])``.

        Returns
        -------
        tuple of jax.Array
            The updated state.
        """
        selected, min_dist = state
        diff = points - points[selected[i - 1]]
        # Summed axis by axis, as every other implementation does.
        dist = diff[:, 0] * diff[:, 0]
        for axis in range(1, points.shape[1]):
            dist = dist + diff[:, axis] * diff[:, axis]
        min_dist = jnp.minimum(min_dist, dist)
        # argmax returns the first of equal maxima.
        return selected.at[i].set(jnp.argmax(min_dist).astype(jnp.int32)), min_dist

    state = (
        jnp.zeros(num_samples, jnp.int32).at[0].set(start.astype(jnp.int32)),
        jnp.full(points.shape[0], jnp.inf, jnp.float32),
    )
    selected: jax.Array = jax.lax.fori_loop(1, num_samples, step, state)[0]
    return selected


def farthest_point_sampling(
    points: Float[jax.Array, "*batch n_points dim"],
    num_samples: int,
    start: Int[jax.Array, "*batch"] | None = None,
) -> Int[jax.Array, "*batch num_samples"]:
    """
    Pick ``num_samples`` points of each cloud that are far from each other.

    Greedy: the first sample is ``start`` (point 0 when ``start`` is
    ``None``), and each next sample is the point whose squared distance to
    the nearest sample so far is largest (ties go to the lowest index).
    Leading batch dims hold independent point clouds; indices are local to
    each cloud.

    Parameters
    ----------
    points : Float[jax.Array, "*batch n_points dim"]
        Point cloud(s), float32, finite. Any ``dim >= 1``.
    num_samples : int
        Samples per cloud, ``1 <= num_samples <= n_points``. Static under jit.
    start : Int[jax.Array, "*batch"] or None, optional
        Initial point index per cloud, int32 or int64, in ``[0, n_points)``.
        Defaults to point 0.

    Returns
    -------
    Int[jax.Array, "*batch num_samples"]
        Int32 indices into the matching cloud, in the order they were picked.

    Raises
    ------
    ValueError
        If shapes or ``num_samples``'s range are invalid.
    TypeError
        If ``points`` is not float32, ``start`` is not int32/int64, or
        ``num_samples`` is not an int.

    Notes
    -----
    Discrete and non-differentiable (forward-only). This is a ``fori_loop``
    over the samples with one pass over all points each (O(N * num_samples)
    time); there is no compiled-backend path yet.
    """
    FARTHEST_POINT_SAMPLING.validate(
        spec(points), num_samples, None if start is None else spec(start)
    )
    out_shape, _ = FARTHEST_POINT_SAMPLING.abstract_eval(tuple(points.shape), num_samples)
    n_clouds = math.prod(points.shape[:-2])
    clouds = points.reshape(n_clouds, *points.shape[-2:])
    starts = jnp.zeros(n_clouds, jnp.int32) if start is None else start.reshape(n_clouds)
    return jax.vmap(lambda cloud, s: _sample_cloud(cloud, num_samples, s))(clouds, starts).reshape(
        out_shape
    )
