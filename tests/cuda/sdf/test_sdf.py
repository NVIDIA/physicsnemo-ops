# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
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

"""sdf on CuPy arrays: results equal the torch frontend's, and float64
vertices are rejected."""

from __future__ import annotations

import numpy as np
import pytest

from support import sdf_meshes as meshes

torch = pytest.importorskip("torch")

from physicsnemo_ops.torch import sdf_build, sdf_query


def _t(a, device, dtype=None):
    t = torch.from_numpy(np.ascontiguousarray(a))
    return t.to(device) if dtype is None else t.to(device=device, dtype=dtype)


@pytest.mark.gpu
@pytest.mark.cupy
def test_cupy_frontend_matches_torch():
    import cupy as cp

    from physicsnemo_ops import cuda as cuda_ops

    v, f = meshes.make_car_mesh(3)
    rng = np.random.default_rng(8)
    q = meshes.car_box_points(rng, 5000)
    st_t = sdf_build(_t(v, "cuda"), _t(f, "cuda"))
    sdf_t, cp_t, face_t, feat_t = sdf_query(st_t, _t(q, "cuda"), return_feature=True)
    st_c = cuda_ops.sdf_build(cp.asarray(v), cp.asarray(f))
    sdf_c, cp_c, face_c, feat_c = cuda_ops.sdf_query(st_c, cp.asarray(q), return_feature=True)
    assert np.array_equal(cp.asnumpy(sdf_c), sdf_t.cpu().numpy())
    assert np.array_equal(cp.asnumpy(cp_c), cp_t.cpu().numpy())
    assert np.array_equal(cp.asnumpy(face_c), face_t.cpu().numpy())
    assert np.array_equal(cp.asnumpy(feat_c), feat_t.cpu().numpy())
    with pytest.raises(TypeError):
        cuda_ops.sdf_build(cp.asarray(v).astype(cp.float64), cp.asarray(f))


@pytest.mark.gpu
@pytest.mark.cupy
def test_sdf_build_takes_int64_faces():
    """CuPy's default integer is int64: the faces are converted, as in torch and JAX."""
    import cupy

    from physicsnemo_ops.cuda import sdf_build, sdf_query

    vertices = cupy.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=cupy.float32)
    structure = sdf_build(vertices, cupy.asarray([[0, 1, 2]]))
    assert structure.faces.dtype == cupy.int32
    # float64 points are converted to the structure's dtype, as in torch and JAX.
    sdf, _, face = sdf_query(structure, cupy.asarray([[0.2, 0.2, 1.0]]))
    assert sdf.dtype == cupy.float32
    assert float(sdf[0]) == 1.0 and int(face[0]) == 0
