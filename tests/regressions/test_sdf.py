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

"""Regression tests for fixed bugs in the JAX signed-distance fallback."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def no_backend(monkeypatch):
    """Run the frontends' own implementations (the bugs below are in those)."""
    monkeypatch.setenv("PNO_IMPL", "-backend")


jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

import physicsnemo_ops.jax as pj  # noqa: E402
import physicsnemo_ops.torch as pt  # noqa: E402

pytestmark = [pytest.mark.jax, pytest.mark.torch]


def both(vertices, faces, points, **kwargs):
    """(torch result, JAX result) of sdf_query with the closest feature."""
    v, f, p = (np.asarray(a) for a in (vertices, faces, points))
    t_st = pt.sdf_build(torch.from_numpy(v), torch.from_numpy(f))
    j_st = pj.sdf_build(jnp.asarray(v), jnp.asarray(f))
    want = pt.sdf_query(t_st, torch.from_numpy(p), return_feature=True, **kwargs)
    got = pj.sdf_query(j_st, jnp.asarray(p), return_feature=True, **kwargs)
    return [t.numpy() for t in want], [np.asarray(a) for a in got]


TRIANGLE = (
    np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32),
    np.array([[0, 1, 2]], np.int32),
)


def test_jax_pseudo_normal_sign_on_an_open_mesh(no_backend):
    want, got = both(*TRIANGLE, np.array([[0.2, 0.2, -1.0]], np.float32))
    assert want[0].tolist() == [-1.0]
    np.testing.assert_array_equal(got[0], want[0])


def test_jax_closest_point_on_a_degenerate_face(no_backend):
    vertices = np.array([[0, 0, 0], [2, 0, 0], [0, 0, 0]], np.float32)
    want, got = both(
        vertices, np.array([[0, 2, 1]], np.int32), np.array([[1, 1, 0]], np.float32), sign="none"
    )
    assert want[1].tolist() == [[1.0, 0.0, 0.0]]
    np.testing.assert_allclose(got[0], want[0], rtol=1e-6)
    np.testing.assert_allclose(got[1], want[1], atol=1e-6)
    np.testing.assert_array_equal(got[3], want[3])


def test_jax_very_far_point_still_hits(no_backend):
    want, got = both(*TRIANGLE, np.array([[0, 0, 3e19]], np.float32), sign="none")
    assert want[2].tolist() == [0]
    np.testing.assert_array_equal(got[2].astype(np.int64), want[2].astype(np.int64))


def test_jax_sdf_build_rejects_float_faces(no_backend):
    vertices, faces = TRIANGLE
    with pytest.raises(TypeError, match="faces"):
        pt.sdf_build(torch.from_numpy(vertices), torch.from_numpy(faces).float())
    with pytest.raises(TypeError, match="faces"):
        pj.sdf_build(jnp.asarray(vertices), jnp.asarray(faces, dtype=jnp.float32))


@pytest.mark.parametrize("sign", ["pseudo_normal", "winding_number", "none"])
@pytest.mark.parametrize("closed", [True, False])
def test_jax_fallback_matches_torch_on_random_points(no_backend, sign, closed):
    """Distances, signs and closest points agree, on a closed and an open mesh."""
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], np.int32)  # outward normals
    if not closed:
        faces = faces[:3]
    rng = np.random.default_rng(0)
    points = rng.uniform(-0.5, 1.5, (400, 3)).astype(np.float32)
    points[:8] = np.repeat(vertices, 2, axis=0) + 0.25 * np.sign(rng.standard_normal((8, 3)))
    want, got = both(vertices, faces, points.astype(np.float32), sign=sign)
    np.testing.assert_allclose(got[0], want[0], atol=1e-6)
    np.testing.assert_allclose(got[1], want[1], atol=1e-6)
    # A point nearest to a shared edge or corner is equally far from several
    # faces; rounding may pick another of them, so the ids need not all agree.
    same_face = got[2].astype(np.int64) == want[2].astype(np.int64)
    assert same_face.mean() > 0.95
    np.testing.assert_array_equal(got[3][same_face], want[3][same_face])


def test_jax_sdf_build_takes_int64_faces_with_x64(no_backend):
    """Every frontend takes int32 or int64 faces and stores int32."""
    vertices, faces = TRIANGLE
    before = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        structure = pj.sdf_build(jnp.asarray(vertices), jnp.asarray(faces, dtype=jnp.int64))
    finally:
        jax.config.update("jax_enable_x64", before)
    assert structure.faces.dtype == jnp.int32
    assert (
        pt.sdf_build(torch.from_numpy(vertices), torch.from_numpy(faces).long()).faces.dtype
        == torch.int32
    )
