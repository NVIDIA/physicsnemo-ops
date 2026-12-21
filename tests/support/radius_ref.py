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

"""Contract check for radius_search results against the torch oracle (support/oracles.py)."""

from __future__ import annotations

from typing import Any

import numpy as np


def _to_numpy(array: Any) -> np.ndarray:
    if hasattr(array, "detach"):
        array = array.detach().cpu()
    return np.asarray(array)


def assert_matches_reference(
    points: Any,
    queries: Any,
    indices: Any,
    counts: Any,
    radius: float,
    max_neighbors: int,
) -> None:
    """Check (indices, counts) against an exhaustive float64 search.

    Accepts unbatched ``(N, 3)``/``(Q, 3)`` or batched ``(B, N, 3)``/``(B, Q, 3)``
    torch tensors or array-likes. Counts must equal ``min(hits, K)``; the valid
    prefix must be unique, in range, equal to the hit set when it fits and a
    subset of it otherwise; padding must be zero.
    """
    points_np = _to_numpy(points)
    queries_np = _to_numpy(queries)
    indices_np = _to_numpy(indices)
    counts_np = _to_numpy(counts)

    if points_np.ndim == 2:
        points_np = points_np[None]
        queries_np = queries_np[None]
        indices_np = indices_np[None]
        counts_np = counts_np[None]

    assert points_np.ndim == queries_np.ndim == 3
    assert points_np.shape[0] == queries_np.shape[0]
    assert points_np.shape[-1] == queries_np.shape[-1] == 3
    assert indices_np.shape == (points_np.shape[0], queries_np.shape[1], max_neighbors)
    assert counts_np.shape == (points_np.shape[0], queries_np.shape[1])
    assert indices_np.dtype == np.int32
    assert counts_np.dtype == np.int32

    from support.oracles import radius_hits

    hits = radius_hits(points_np, queries_np, radius)
    for batch_index in range(points_np.shape[0]):
        for query_index in range(queries_np.shape[1]):
            expected = hits[batch_index][query_index]
            count = int(counts_np[batch_index, query_index])
            expected_count = min(len(expected), max_neighbors)
            assert count == expected_count, (
                f"batch {batch_index}, query {query_index}: expected count "
                f"{expected_count}, got {count}"
            )
            actual = indices_np[batch_index, query_index, :count].tolist()
            assert all(0 <= index < points_np.shape[1] for index in actual)
            assert len(actual) == len(set(actual))
            if len(expected) <= max_neighbors:
                assert set(actual) == expected
            else:
                assert set(actual).issubset(expected)
            assert np.all(indices_np[batch_index, query_index, count:] == 0)


def assert_csr_matches_reference(
    points: Any,
    queries: Any,
    indices: Any,
    offsets: Any,
    radius: float,
) -> None:
    """Check CSR ``(indices, offsets)`` against the exhaustive float64 oracle."""
    points_np = _to_numpy(points)
    queries_np = _to_numpy(queries)
    indices_np = _to_numpy(indices)
    offsets_np = _to_numpy(offsets)

    if points_np.ndim == 2:
        points_np = points_np[None]
        queries_np = queries_np[None]

    batch, n, _ = points_np.shape
    num_queries = queries_np.shape[1]
    assert indices_np.ndim == 1 and indices_np.dtype == np.int32
    assert offsets_np.shape == (batch * num_queries + 1,) and offsets_np.dtype == np.int32
    assert int(offsets_np[0]) == 0
    assert int(offsets_np[-1]) == indices_np.shape[0]
    assert np.all(offsets_np[1:] >= offsets_np[:-1])

    from support.oracles import radius_hits

    hits = radius_hits(points_np, queries_np, radius)
    for b in range(batch):
        point_offset = b * n
        for q in range(num_queries):
            row = b * num_queries + q
            lo, hi = int(offsets_np[row]), int(offsets_np[row + 1])
            actual = indices_np[lo:hi].tolist()
            assert len(actual) == len(set(actual))
            expected = {point_offset + p for p in hits[b][q]}
            assert set(actual) == expected, (
                f"batch {b}, query {q}: expected {len(expected)} hits, got {len(actual)}"
            )
