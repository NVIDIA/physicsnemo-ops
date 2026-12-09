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

"""
Oracles: the obviously-correct definition of each op, in torch.

Short, float64 where it matters, and slow on purpose. The ``native``
implementation of each op is checked against its oracle; every other
implementation (backend, Triton) and framework (JAX, CuPy) is then held to
the same contract. Inputs and outputs are host arrays (numpy or anything
``torch.as_tensor`` takes), so tests in any framework can call them.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

import torch


def _host(a: Any) -> torch.Tensor:
    """Turn a host or device array from any framework into a CPU tensor."""
    if isinstance(a, torch.Tensor):
        return a.detach().cpu()
    if hasattr(a, "get"):  # cupy
        a = a.get()
    return torch.as_tensor(np.asarray(a))


def segment_sum(data: Any, segment_ids: Any, num_segments: int) -> np.ndarray:
    """
    ``out[s] = sum of data rows with segment_ids == s`` (float64, cast back).

    A one-hot matrix product: no scatter, no ordering questions.
    """
    x = _host(data)
    ids = _host(segment_ids).long()
    onehot = torch.nn.functional.one_hot(ids, num_segments).double()
    flat = x.double().reshape(x.shape[0], math.prod(x.shape[1:]))
    out = (onehot.T @ flat).reshape(num_segments, *x.shape[1:])
    return out.to(x.dtype).numpy()


def knn(points: Any, queries: Any, k: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact kNN by sorting every distance; ties go to the lower point index.

    Squared distances are float32, non-finite distances never match, and
    missing slots are ``-1`` / ``+inf``. Leading batch dims hold independent
    clouds.
    """
    p = _host(points).float()
    q = _host(queries).float()
    batch = p.shape[:-2]
    p = p.reshape(math.prod(batch), p.shape[-2], 3)
    q = q.reshape(math.prod(batch), q.shape[-2], 3)
    idx = torch.full((p.shape[0], q.shape[1], k), -1, dtype=torch.int32)
    dist = torch.full((p.shape[0], q.shape[1], k), torch.inf)
    for b in range(p.shape[0]):
        d = p[b][None] - q[b][:, None]
        d2 = d[..., 0] * d[..., 0] + d[..., 1] * d[..., 1] + d[..., 2] * d[..., 2]
        d2 = torch.where(torch.isfinite(d2), d2, torch.inf)
        order = torch.sort(d2, dim=1, stable=True).indices[:, :k]
        found = torch.gather(d2, 1, order)
        m = order.shape[1]
        idx[b, :, :m] = torch.where(torch.isinf(found), -1, order).int()
        dist[b, :, :m] = found
    shape = (*batch, q.shape[1], k)
    return idx.reshape(shape).numpy(), dist.reshape(shape).numpy()


def farthest_point_sampling(points: Any, num_samples: int, start: Any | None = None) -> np.ndarray:
    """
    Greedy farthest-point sampling, one cloud and one sample at a time.

    Starts at ``start`` (point 0 when None); each next sample is the point
    farthest (float32 squared distance, summed in axis order) from the samples
    so far, lowest index on a tie. Leading batch dims hold independent clouds.
    """
    p = _host(points).float()
    batch = p.shape[:-2]
    n_clouds = math.prod(batch)
    p = p.reshape(n_clouds, *p.shape[-2:])
    st = (
        torch.zeros(n_clouds, dtype=torch.int32)
        if start is None
        else _host(start).int().reshape(n_clouds)
    )
    out = torch.zeros((n_clouds, num_samples), dtype=torch.int32)
    for b in range(n_clouds):
        out[b, 0] = st[b]
        nearest = torch.full((p.shape[1],), torch.inf)
        for s in range(1, num_samples):
            diff = p[b] - p[b, out[b, s - 1]]
            d2 = torch.zeros(p.shape[1])
            for axis in range(p.shape[2]):
                d2 = d2 + diff[:, axis] * diff[:, axis]
            nearest = torch.minimum(nearest, d2)
            out[b, s] = torch.nonzero(nearest == nearest.max())[0, 0]
    return out.reshape(*batch, num_samples).numpy()


def radius_hits(points: Any, queries: Any, radius: float) -> list[list[set[int]]]:
    """
    The set of point indices within ``radius`` of each query (float64, inclusive).

    Returns ``hits[b][q]`` for batched ``(B, N, 3)`` / ``(B, Q, 3)`` inputs, or
    a batch of one for ``(N, 3)`` / ``(Q, 3)``. NaN / inf points never hit.
    """
    p = _host(points).double()
    q = _host(queries).double()
    if p.ndim == 2:
        p, q = p[None], q[None]
    out = []
    for b in range(p.shape[0]):
        d2 = ((p[b][None] - q[b][:, None]) ** 2).sum(-1)
        hit = d2 <= radius * radius  # NaN compares False
        out.append([set(torch.nonzero(row).flatten().tolist()) for row in hit])
    return out


def segment_reduce(
    kind: str, data: Any, segment_ids: Any, num_segments: int, init: Any = None
) -> np.ndarray:
    """
    Per-segment ``min`` or ``max`` of the rows of ``data``.

    Empty segments are 0, or ``init`` when given (include-self).
    Computed segment by segment with a masked reduction.
    """
    x = _host(data)
    ids = _host(segment_ids).long()
    if x.dtype.is_floating_point:
        identity = torch.inf if kind == "min" else -torch.inf
    else:
        info = torch.iinfo(x.dtype)
        identity = info.max if kind == "min" else info.min
    out = torch.full((num_segments, *x.shape[1:]), identity, dtype=x.dtype)
    if init is not None:
        out = _host(init).clone()
    reduce = torch.minimum if kind == "min" else torch.maximum
    for s in range(num_segments):
        rows = x[ids == s]
        if rows.shape[0]:
            best = rows.amin(0) if kind == "min" else rows.amax(0)
            out[s] = reduce(out[s], best)
        elif init is None:
            out[s] = 0
    return out.numpy()


def segment_reduce_csr(op: str, values: Any, offsets: Any, ddof: int = 0) -> np.ndarray:
    """
    ``sum`` / ``mean`` / ``var`` / ``min`` / ``max`` over CSR segments.

    ``offsets`` has ``num_segments + 1`` entries; segment ``s`` is
    ``values[offsets[s]:offsets[s + 1]]``. float64 accumulation; empty segments
    (and ``var`` with ``count - ddof <= 0``) give 0 in every mode.
    """
    x = _host(values)
    cuts = _host(offsets).long().tolist()
    fns = {
        "sum": lambda s: s.sum(0),
        "mean": lambda s: s.mean(0),
        "var": lambda s: s.var(0, correction=ddof),
        "min": lambda s: s.amin(0),
        "max": lambda s: s.amax(0),
    }
    rows = []
    for lo, hi in itertools.pairwise(cuts):
        seg = x[lo:hi].double()
        if seg.shape[0] == 0 or (op == "var" and seg.shape[0] - ddof <= 0):
            rows.append(torch.zeros(x.shape[1:], dtype=torch.float64))
        else:
            rows.append(fns[op](seg))
    if not rows:
        return np.zeros((0, *x.shape[1:]), dtype=x.numpy().dtype)
    return torch.stack(rows).to(x.dtype).numpy()


def knn_distances(points: Any, queries: Any, k: int, pairs: int = 1 << 24) -> np.ndarray:
    """
    The k smallest squared distances per query, in float64, chunked over queries.

    A memory-bounded companion to :func:`knn` for large clouds (distances
    only: ties do not matter for them). Unbatched ``(N, 3)`` / ``(Q, 3)``;
    runs on the GPU when one is available.
    """
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    p = _host(points).double().to(dev)
    q = _host(queries).double().to(dev)
    kk = min(k, p.shape[0])
    chunk = max(1, pairs // max(1, p.shape[0]))  # ~400 MB of float64 temporaries
    out = torch.full((q.shape[0], k), torch.inf, dtype=torch.float64, device=dev)
    for lo in range(0, q.shape[0], chunk):
        d2 = ((p[None] - q[lo : lo + chunk, None]) ** 2).sum(-1)
        d2 = torch.where(torch.isfinite(d2), d2, torch.inf)
        out[lo : lo + chunk, :kk] = torch.topk(d2, kk, dim=1, largest=False).values
    return out.cpu().numpy()


def assert_knn_exact(points: Any, queries: Any, indices: Any, dists: Any, k: int) -> None:
    """
    Check an unbatched kNN result against the oracle distances.

    Distances must match :func:`knn_distances` (to float32 rounding); the
    indices must select points at exactly those distances (ties may resolve
    to any equally near point), and missing slots must be ``-1`` / ``+inf``.
    """
    p = _host(points).double()
    q = _host(queries).double()
    idx = _host(indices).long()
    d2 = _host(dists).double()
    ref = torch.from_numpy(knn_distances(points, queries, k))
    torch.testing.assert_close(d2, ref, rtol=1e-4, atol=1e-6)
    found = idx >= 0
    assert torch.equal(found, torch.isfinite(ref)), "padding differs from the oracle"
    chosen_d2 = ((p[idx.clamp(min=0)] - q[:, None, :]) ** 2).sum(-1)
    torch.testing.assert_close(chosen_d2[found], ref[found], rtol=1e-4, atol=1e-6)
