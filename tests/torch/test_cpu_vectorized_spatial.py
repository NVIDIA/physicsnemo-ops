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

"""Parity tests for the pure-PyTorch vectorized CPU spatial paths (knn,
radius_search, and sdf above their brute-force thresholds)."""

from __future__ import annotations

import numpy as np
import pytest

from support import sdf_meshes as meshes
from support.radius_ref import assert_matches_reference


@pytest.mark.torch
def test_knn_cpu_grid_matches_brute_force():
    import importlib

    import torch

    knn_mod = importlib.import_module("physicsnemo_ops.torch.knn")

    g = torch.Generator().manual_seed(0)
    pts = torch.rand(1, 5_000, 3, generator=g)
    pts[0, 2_500:] = pts[0, :2_500]  # exact duplicates for tie-breaking
    pts[0, 17] = float("nan")
    qry = torch.rand(1, 300, 3, generator=g)
    qry[0, :20] += 5.0  # outside bounding box
    qry[0, 21] = float("nan")

    idx_grid, d2_grid = knn_mod._native_impl(pts, qry, 8)
    idx_bf, d2_bf = knn_mod._brute_force_native(pts, qry, 8)
    assert torch.equal(idx_grid, idx_bf)
    torch.testing.assert_close(d2_grid, d2_bf, atol=1e-6, rtol=1e-6)


@pytest.mark.torch
@pytest.mark.parametrize("sample", ["points", "volume"])
def test_radius_search_cpu_grid_matches_reference(sample):
    import torch
    from physicsnemo_ops.torch import radius_search

    g = torch.Generator().manual_seed(1)
    pts = torch.rand(4_000, 3, generator=g)
    pts[10] = float("nan")
    qry = torch.rand(250, 3, generator=g)
    qry[5] = float("inf")
    idx, cnt = radius_search(pts, qry, 0.15, 16, sample=sample)
    assert_matches_reference(pts, qry, idx, cnt, 0.15, 16)


@pytest.mark.torch
def test_sdf_cpu_bvh_matches_brute_force():
    import torch
    from physicsnemo_ops.torch import _sdf_native

    v, f = meshes.uv_sphere()
    verts = torch.from_numpy(v)
    faces = torch.from_numpy(f).int()
    g = torch.Generator().manual_seed(2)
    q = torch.rand(200, 3, generator=g) * 3 - 1.5
    q[0] = float("nan")

    res_bvh = _sdf_native.query(q, verts, faces, 2.0, 1, 0.5)
    orig = _sdf_native._CPU_BVH_MIN_FACES
    try:
        _sdf_native._CPU_BVH_MIN_FACES = faces.shape[0] + 1
        res_bf = _sdf_native.query(q, verts, faces, 2.0, 1, 0.5)
    finally:
        _sdf_native._CPU_BVH_MIN_FACES = orig

    for a, b in zip(res_bvh, res_bf, strict=True):
        np.testing.assert_array_equal(a.numpy(), b.numpy())
