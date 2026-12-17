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

"""sdf: physicsnemo's analytic fixtures (tetrahedron, sphere, L-prism sharp
edges, open sphere), fp64 oracle parity with the tie rule, degenerate faces,
misses, determinism, gradients, opcheck, compile, vmap, the sync-free
contract, CPU <-> CUDA structure portability, and structures shared between
implementations."""

from __future__ import annotations

import math

import numpy as np
import pytest

from support import sdf_meshes as meshes

torch = pytest.importorskip("torch")

from physicsnemo_ops._core.dispatch import IMPL_ENV
from physicsnemo_ops.torch import sdf_build, sdf_query, signed_distance_field
from physicsnemo_ops.torch.sdf import SdfStructure, _sdf_build_op, _sdf_query_op

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]
SIGNS = ["pseudo_normal", "winding_number"]


def _t(a, device, dtype=None):
    t = torch.from_numpy(np.ascontiguousarray(a))
    return t.to(device) if dtype is None else t.to(device=device, dtype=dtype)


def _tensors(st):
    """Every tensor of a structure."""
    return (st.vertices, st.faces, st.flags, *st.data)


def _to_device(st, device):
    """Move a structure: every tensor in it, the opaque data included."""
    return SdfStructure(
        st.vertices.to(device),
        st.faces.to(device),
        st.flags.to(device),
        tuple(t.to(device) for t in st.data),
    )


def _tetra(device, dtype=torch.float32):
    v, f = meshes.tetrahedron()
    return _t(v, device, dtype), _t(f, device)


def _assert_oracle(
    vertices,
    faces,
    points,
    sdf,
    closest,
    face,
    feature,
    max_dist=np.inf,
    sign="winding_number",
    atol=None,
):
    """Compare (sdf, closest, face) with the fp64 brute force, allowing near-ties."""
    v_np, f_np, p_np = (
        x.detach().cpu().numpy().astype(np.float64) for x in (vertices, faces, points)
    )
    f_np = f_np.astype(np.int64)
    ref_sdf, ref_cp, ref_face, _ref_feat = meshes.sdf_reference(v_np, f_np, p_np, max_dist, sign)
    got_sdf = sdf.detach().cpu().numpy().astype(np.float64)
    got_cp = closest.detach().cpu().numpy().astype(np.float64)
    got_face = face.detach().cpu().numpy()
    diag = float(np.linalg.norm(v_np.max(0) - v_np.min(0)))
    atol = 1e-5 * diag if atol is None else atol
    miss = np.isnan(ref_sdf)
    assert np.array_equal(np.isnan(got_sdf), miss)
    assert np.array_equal(got_face[miss], np.full(miss.sum(), -1))
    hit = np.flatnonzero(~miss)
    np.testing.assert_allclose(np.abs(got_sdf[hit]), np.abs(ref_sdf[hit]), atol=atol, rtol=0)
    if sign == "winding_number":
        # `hit` is an index array: select the hits that are also away from the surface.
        sel = hit[np.abs(ref_sdf[hit]) > 0.05 * diag]
        # On an open mesh the winding number can sit near the inside threshold;
        # the op computes it to a finite accuracy, so those signs are not fixed.
        winding = meshes.winding_number(v_np, f_np, p_np[sel])
        sel = sel[np.abs(winding - 0.5) > 0.02]
        assert sel.size > 0
        assert np.array_equal(np.sign(got_sdf[sel]), np.sign(ref_sdf[sel]))
    same = hit[got_face[hit] == ref_face[hit]]
    assert same.size > hit.size // 2
    np.testing.assert_allclose(got_cp[same], ref_cp[same], atol=10 * atol, rtol=0)
    for i in hit:
        # The reported closest point lies on the reported face at the reported distance.
        tri = v_np[f_np[got_face[i]]]
        on_face, _ = meshes._closest_on_triangles(p_np[i], tri[None, 0], tri[None, 1], tri[None, 2])
        assert np.linalg.norm(on_face[0] - got_cp[i]) < 10 * atol, i
        assert abs(np.linalg.norm(p_np[i] - got_cp[i]) - abs(ref_sdf[i])) < atol, i
        # A different face than the oracle's is only allowed at a near-tie.
        if got_face[i] != ref_face[i]:
            assert abs(np.linalg.norm(p_np[i] - on_face[0]) - abs(ref_sdf[i])) < 10 * atol, i


def _sphere_case(device, n=200, dtype=torch.float32):
    v, f = meshes.uv_sphere(20, 40)
    st = sdf_build(_t(v, device, dtype), _t(f, device))
    gen = torch.Generator().manual_seed(7)
    q = (torch.rand(n, 3, generator=gen) * 3 - 1.5).to(device=device, dtype=dtype)
    return st, q


def _miss_rows(out, rows):
    sdf, cp, face, feat = (t.cpu() for t in out)
    assert bool(torch.isnan(sdf[rows]).all()) and bool(torch.isnan(cp[rows]).all())
    assert bool((face[rows] == -1).all()) and bool((feat[rows] == -1).all())


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("sign", SIGNS)
def test_tetrahedron_reference_values(device, dtype, sign):
    """physicsnemo's exact tetrahedron expectations, both sign modes."""
    v, f = _tetra(device, dtype)
    q = torch.tensor([[1.0, 1.0, 1.0], [0.05, 0.1, 0.1]], device=device, dtype=dtype)
    sdf, hit, face = signed_distance_field(v, f.reshape(-1), q, sign=sign)
    assert sdf.dtype == dtype and hit.dtype == dtype and face.dtype == torch.int64
    torch.testing.assert_close(
        sdf, torch.tensor([1.1547, -0.05], device=device, dtype=dtype), atol=1e-4, rtol=0
    )
    torch.testing.assert_close(
        hit,
        torch.tensor([[1 / 3, 1 / 3, 1 / 3], [0.0, 0.1, 0.1]], device=device, dtype=dtype),
        atol=1e-5,
        rtol=0,
    )
    assert face.tolist() == [3, 2]


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("sign", SIGNS)
def test_sphere_analytic(device, sign):
    v, f = meshes.uv_sphere()
    gen = torch.Generator().manual_seed(0)
    q = (torch.rand(50_000, 3, generator=gen) * 3 - 1.5).to(device)
    sdf, hit, face = signed_distance_field(_t(v, device), _t(f, device), q, sign=sign)
    r = q.norm(dim=-1)
    assert (sdf - (r - 1)).abs().max().item() < 5e-3
    away = (r - 1).abs() > 0.02
    assert torch.equal((sdf < 0)[away], (r < 1)[away])
    assert (hit.norm(dim=-1) - 1).abs().max().item() < 5e-3
    assert bool((face >= 0).all()) and bool((face < f.shape[0]).all())


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
def test_l_prism_pseudo_normal_sign_at_sharp_edges(device):
    """Concave (reflex) and convex edges: the pseudo-normal sign is correct."""
    v, f = meshes.l_prism()
    gen = torch.Generator().manual_seed(0)
    lo = torch.tensor([-0.25, -0.25, -0.25])
    hi = torch.tensor([1.25, 1.25, meshes.L_PRISM_HEIGHT + 0.25])
    box = lo + (hi - lo) * torch.rand(100_000, 3, generator=gen)
    reflex = torch.rand(50_000, 3, generator=gen)
    reflex[:, 0] = 0.35 + 0.30 * reflex[:, 0]
    reflex[:, 1] = 0.35 + 0.30 * reflex[:, 1]
    reflex[:, 2] = meshes.L_PRISM_HEIGHT * reflex[:, 2]
    q = torch.cat([box, reflex])
    sdf, _, _ = signed_distance_field(_t(v, device), _t(f, device), q.to(device))
    inside = torch.from_numpy(meshes.l_prism_inside(q.numpy())).to(device)
    away = sdf.abs() > 1e-3
    assert int((((sdf < 0) != inside) & away).sum()) == 0


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
def test_l_prism_winding_sign_at_sharp_edges(device):
    v, f = meshes.l_prism()
    gen = torch.Generator().manual_seed(1)
    lo = torch.tensor([-0.2, -0.2, -0.2])
    hi = torch.tensor([1.2, 1.2, meshes.L_PRISM_HEIGHT + 0.2])
    q = lo + (hi - lo) * torch.rand(40_000, 3, generator=gen)
    sdf, _, _ = signed_distance_field(
        _t(v, device), _t(f, device), q.to(device), sign="winding_number"
    )
    inside = torch.from_numpy(meshes.l_prism_inside(q.numpy())).to(device)
    away = sdf.abs() > 0.05
    assert int((((sdf < 0) != inside) & away).sum()) == 0


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("sign", SIGNS)
def test_thick_l_prism_probe_grid(device, sign):
    """physicsnemo's shifted probe grid on the thick L-prism, both sign modes."""
    v, f = meshes.l_prism_thick()
    q = meshes.l_prism_probe_grid()
    sdf, _, _ = signed_distance_field(_t(v, device), _t(f, device), _t(q, device), sign=sign)
    inside = torch.from_numpy(meshes.inside_l_thick(q)).to(device)
    band = 0.1 if sign == "winding_number" else 1e-3
    away = sdf.abs() > band
    expected = torch.where(inside, -1.0, 1.0).to(sdf.dtype)
    assert torch.all(sdf[away].sign() == expected[away])


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
def test_winding_sign_non_watertight(device):
    v, f = meshes.uv_sphere(open_south=True)
    gen = torch.Generator().manual_seed(1)
    q = torch.rand(4096, 3, generator=gen) * 3 - 1.5
    r = q.norm(dim=-1)
    near_hole = (q[:, 2] < -0.7) | ((q - torch.tensor([[0.0, 0.0, -1.0]])).norm(dim=-1) < 0.5)
    away = ((r - 1).abs() > 0.1) & ~near_hole
    sdf, _, _ = signed_distance_field(
        _t(v, device), _t(f, device), q.to(device), sign="winding_number"
    )
    assert int((((sdf.cpu() < 0) != (r < 1)) & away).sum()) == 0


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("variant", ["watertight", "open", "disparity"])
def test_car_oracle_parity(device, variant):
    """fp64 brute-force parity (distance, closest point, face tie rule) on a car mesh."""
    v, f = meshes.make_car_mesh(3, variant)  # 1280 faces
    rng = np.random.default_rng(0)
    q = np.concatenate([meshes.car_box_points(rng, 300), v[rng.integers(0, len(v), 100)] * 1.01])
    st = sdf_build(_t(v, device), _t(f, device))
    sdf, cp, face, feat = sdf_query(st, _t(q, device), sign="winding_number", return_feature=True)
    _assert_oracle(st.vertices, st.faces, _t(q, device), sdf, cp, face, feat)


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
def test_miss_sentinels_and_max_dist(device):
    v, f = _tetra(device)
    st = sdf_build(v, f)
    q = torch.tensor([[1.0, 1.0, 1.0], [0.05, 0.1, 0.1], [0.0, 0.0, 0.0]], device=device)
    sdf, cp, face, feat = sdf_query(st, q, max_dist=1.0, return_feature=True)
    assert math.isnan(sdf[0].item()) and bool(torch.isnan(cp[0]).all())
    assert face[0].item() == -1 and feat[0].item() == -1
    assert face[1].item() == 2 and feat[1].item() == 0
    # Equality is a miss (strict), zero hits only surface points, inf never misses.
    _sdf_eq, _, face_eq = sdf_query(st, q, max_dist=math.sqrt(4.0 / 3.0))
    assert face_eq[0].item() == -1
    _sdf0, _, face0 = sdf_query(st, q, max_dist=0.0)
    assert face0.tolist() == [
        -1,
        -1,
        -1,
    ]  # the origin sits on three faces at distance 0 -> strict miss
    _sdf_inf, _, face_inf = sdf_query(st, q, max_dist=math.inf)
    assert bool((face_inf >= 0).all())
    with pytest.raises(ValueError):
        sdf_query(st, q, max_dist=-1.0)


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
def test_index_layouts_and_one_shot_casting(device):
    v, f = _tetra(device)
    q = torch.tensor([[1.0, 1.0, 1.0], [0.05, 0.1, 0.1]], device=device, dtype=torch.float64)
    a = signed_distance_field(v, f, q)
    b = signed_distance_field(v, f.reshape(-1), q)
    for x, y in zip(a, b, strict=True):
        assert torch.equal(x, y)
    assert a[0].dtype == torch.float64 and a[1].dtype == torch.float64
    st64 = sdf_build(v.double(), f.to(torch.int64)) if device == "cpu" else None
    if st64 is not None:
        assert st64.vertices.dtype == torch.float64 and st64.faces.dtype == torch.int32


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
def test_empty_queries_and_leading_dims(device):
    v, f = _tetra(device)
    st = sdf_build(v, f)
    sdf, cp, face = sdf_query(st, torch.empty(0, 3, device=device))
    assert sdf.shape == (0,) and cp.shape == (0, 3) and face.shape == (0,)
    q = torch.rand(4, 5, 3, device=device)
    sdf, cp, face = sdf_query(st, q)
    assert sdf.shape == (4, 5) and cp.shape == (4, 5, 3) and face.shape == (4, 5)
    flat = sdf_query(st, q.reshape(-1, 3))
    assert torch.equal(sdf.reshape(-1), flat[0])
    with pytest.raises(ValueError):
        sdf_build(v, f[:0])


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
def test_degenerate_faces_are_kept(device):
    """Collapsed, point, sliver and repeated-vertex faces: never skipped."""
    # (a) physicsnemo's case: a degenerate face [0, 1, 1] plus a far valid triangle.
    v = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [4.0, 0.0, 0.0], [4.0, 1.0, 0.0], [4.0, 0.0, 1.0]],
        device=device,
    )
    f = torch.tensor([[0, 1, 1], [2, 3, 4]], device=device, dtype=torch.int32)
    st = sdf_build(v, f)
    assert st.flags[1].item() == 1
    q = torch.tensor([[0.5, 0.2, 0.0], [4.0, 0.0, 0.0]], device=device)
    sdf, _cp, face, feat = sdf_query(st, q, sign="none", return_feature=True)
    assert abs(sdf[0].item() - 0.2) < 1e-6 and face[0].item() == 0 and feat[0].item() == 1
    assert abs(sdf[1].item()) < 1e-6 and face[1].item() == 1
    # (b) a point face and a sliver inside a watertight sphere leave the field intact.
    sv, sf = meshes.uv_sphere(20, 40)
    extra_v = np.array([[0.3, 0.3, 0.3], [0.31, 0.3, 0.3], [0.32, 0.3, 0.3 + 1e-8]], np.float32)
    n0 = sv.shape[0]
    sf2 = np.concatenate([sf, [[n0, n0, n0], [n0, n0 + 1, n0 + 2]]]).astype(np.int32)
    st2 = sdf_build(_t(np.concatenate([sv, extra_v]), device), _t(sf2, device))
    assert st2.flags[1].item() == 2
    gen = torch.Generator().manual_seed(3)
    q = torch.rand(5000, 3, generator=gen).to(device) * 2 - 1
    q = q[(q - torch.tensor([0.3, 0.3, 0.3], device=device)).norm(dim=-1) > 0.2]
    r = q.norm(dim=-1)
    away = (r - 1).abs() > 0.03
    # Winding number: the degenerate faces contribute nothing, so the sign is exact.
    sdf, _, face = sdf_query(st2, q, sign="winding_number")
    assert torch.equal((sdf < 0)[away], (r < 1)[away])
    # Pseudo-normal: an isolated degenerate face has no orientation (positive by
    # contract); every point whose closest face is a real one is signed correctly.
    sdf, _, face = sdf_query(st2, q, sign="pseudo_normal")
    real = face < sf.shape[0]
    assert torch.equal((sdf < 0)[away & real], (r < 1)[away & real])
    assert bool((sdf[~real] > 0).all())


@pytest.mark.torch
def test_cpu_rejects_out_of_range_indices():
    v, f = _tetra("cpu")
    f = f.clone()
    f[0, 0] = 12
    with pytest.raises(ValueError, match="out of range"):
        sdf_build(v, f)


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
def test_deterministic_and_permutation_invariant(device):
    v, f = meshes.make_car_mesh(4)
    st = sdf_build(_t(v, device), _t(f, device))
    rng = np.random.default_rng(5)
    q = _t(meshes.car_box_points(rng, 20_000), device)
    a = sdf_query(st, q, sign="winding_number", return_feature=True)
    b = sdf_query(st, q, sign="winding_number", return_feature=True)
    assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))
    perm = torch.randperm(q.shape[0], generator=torch.Generator().manual_seed(1)).to(device)
    c = sdf_query(st, q[perm], sign="winding_number", return_feature=True)
    assert all(torch.equal(x[perm], y) for x, y in zip(a, c, strict=True))


@pytest.mark.gpu
@pytest.mark.torch
def test_structure_built_on_cpu_queries_on_cuda():
    v, f = meshes.make_car_mesh(4)
    st_cpu = sdf_build(_t(v, "cpu"), _t(f, "cpu"))
    st_moved = _to_device(st_cpu, "cuda")
    st_cuda = sdf_build(_t(v, "cuda"), _t(f, "cuda"))
    rng = np.random.default_rng(6)
    q = _t(meshes.car_box_points(rng, 20_000), "cuda")
    a = sdf_query(st_moved, q, sign="winding_number")
    b = sdf_query(st_cuda, q, sign="winding_number")
    assert (a[0] - b[0]).abs().max().item() < 1e-5
    assert torch.equal(a[2], b[2])


@pytest.mark.torch
def test_gradcheck_cpu_f64():
    st, q = _sphere_case("cpu", n=24, dtype=torch.float64)
    # Keep the closest feature stable under the finite-difference perturbation.
    _, _, face0, feat0 = sdf_query(st, q, return_feature=True)
    stable = torch.ones(q.shape[0], dtype=torch.bool)
    for d in range(3):
        for s in (-1, 1):
            qq = q.clone()
            qq[:, d] += s * 1e-4
            _, _, face, feat = sdf_query(st, qq, return_feature=True)
            stable &= (feat == feat0) & (face == face0)
    q = q[stable].requires_grad_(True)
    assert q.shape[0] >= 8
    # The stable set exercises a face, an edge and a vertex feature.
    codes = set(feat0[stable].tolist())
    assert 0 in codes and codes & {1, 2, 3} and codes & {4, 5, 6}

    def fn(p):
        sdf, cp, _ = sdf_query(st, p)
        return sdf, cp

    assert torch.autograd.gradcheck(fn, (q,), eps=1e-6, atol=1e-5)
    assert torch.autograd.gradgradcheck(fn, (q,), eps=1e-6, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.torch
def test_grad_matches_finite_differences_cuda():
    st, q = _sphere_case("cuda", n=2000)
    q = q.requires_grad_(True)
    sdf, cp, face0, feat0 = sdf_query(st, q, return_feature=True)
    (sdf.sum() + cp.sum()).backward()
    eps = 1e-3
    grad_fd = torch.zeros_like(q)
    stable = torch.ones(q.shape[0], dtype=torch.bool, device="cuda")
    for d in range(3):
        e = torch.zeros(3, device="cuda")
        e[d] = eps
        sp, cpp, facep, fp = sdf_query(st, (q + e).detach(), return_feature=True)
        sm, cpm, facem, fm = sdf_query(st, (q - e).detach(), return_feature=True)
        stable &= (fp == feat0) & (fm == feat0) & (facep == face0) & (facem == face0)
        grad_fd[:, d] = ((sp + cpp.sum(-1)) - (sm + cpm.sum(-1))) / (2 * eps)
    err = (q.grad - grad_fd).abs().max(dim=-1).values
    assert err[stable].max().item() < 2e-2


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
def test_grad_zero_on_misses_and_finite_everywhere(device):
    st, q = _sphere_case(device, n=500)
    q = q.requires_grad_(True)
    sdf, _cp, face = sdf_query(st, q, max_dist=0.3)
    torch.where(torch.isnan(sdf), torch.zeros_like(sdf), sdf).sum().backward()
    assert bool(torch.isfinite(q.grad).all())
    assert bool((q.grad[face == -1] == 0).all())


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
def test_opcheck(device):
    v, f = _tetra(device)
    torch.library.opcheck(_sdf_build_op, (v, f))
    st = sdf_build(v, f)
    q = torch.rand(37, 3, device=device, requires_grad=True)
    args = (q, st.vertices, st.faces, st.flags, list(st.data), math.inf, 1, 2.0, 0.5)
    torch.library.opcheck(_sdf_query_op, args)


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
def test_compile_fullgraph(device):
    v, f = meshes.uv_sphere(10, 20)
    vt, ft = _t(v, device), _t(f, device)
    gen = torch.Generator().manual_seed(2)
    q = (torch.rand(300, 3, generator=gen) * 3 - 1.5).to(device)

    def build_and_query(vv, ff, p):
        st = sdf_build(vv, ff)
        return sdf_query(st, p, sign="winding_number")

    eager = build_and_query(vt, ft, q)
    compiled = torch.compile(build_and_query, fullgraph=True)(vt, ft, q)
    for a, b in zip(eager, compiled, strict=True):
        assert torch.equal(a, b)
    st = sdf_build(vt, ft)
    query_only = torch.compile(lambda p: sdf_query(st, p)[0], fullgraph=True)
    assert torch.equal(query_only(q), sdf_query(st, q)[0])


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
def test_vmap(device):
    st, q = _sphere_case(device, n=60)
    batched = q.reshape(3, 20, 3)
    out = torch.vmap(lambda p: sdf_query(st, p)[0])(batched)
    ref = torch.stack([sdf_query(st, p)[0] for p in batched])
    assert torch.equal(out, ref)
    with pytest.raises(NotImplementedError):
        torch.vmap(lambda vv: sdf_query(st._replace(vertices=vv), q)[0])(
            st.vertices.unsqueeze(0).expand(2, *st.vertices.shape)
        )


def _backend_serves(vertices, faces) -> bool:
    """Whether the backend serves sdf for this mesh (some properties only it has)."""
    from physicsnemo_ops.torch.sdf import sdf_build_impls

    return sdf_build_impls.select(vertices, faces).name == "backend"


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("sign", SIGNS)
def test_sync_free(sign):
    """Build + query and the one-shot must not synchronize with the host."""
    v, f = meshes.uv_sphere(20, 40)
    vt, ft = _t(v, "cuda"), _t(f, "cuda")
    q = torch.rand(8192, 3, device="cuda") * 3 - 1.5
    signed_distance_field(vt, ft, q, sign=sign)  # warm-up (allocator, lazy init)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        st = sdf_build(vt, ft)
        sdf_query(st, q, sign=sign)
        signed_distance_field(vt, ft, q, sign=sign)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()


@pytest.mark.torch
def test_argument_errors():
    v, f = _tetra("cpu")
    st = sdf_build(v, f)
    q = torch.rand(4, 3)
    with pytest.raises(ValueError):
        sdf_query(st, q, sign="closest")
    with pytest.raises(ValueError):
        sdf_query(st, q, threshold=1.5)
    with pytest.raises(ValueError):
        sdf_query(st, q, accuracy=0.0)
    with pytest.raises(ValueError):
        sdf_query(st, torch.rand(4, 2))
    with pytest.raises(TypeError):
        sdf_build(v.int(), f)
    with pytest.raises(ValueError):
        sdf_build(v[:, :2], f)
    # The contract lives in the op definitions; the frontend raises their errors.
    with pytest.raises(TypeError, match="int32 or int64"):
        sdf_build(v, f.to(torch.int16))
    with pytest.raises(TypeError, match="SdfStructure"):
        sdf_query(tuple(st), q)
    with pytest.raises(TypeError, match="floating point"):
        signed_distance_field(v, f, q.int())
    with pytest.raises(ValueError, match="3 \\* F"):
        signed_distance_field(v, f.reshape(-1)[:-1], q)


@pytest.mark.torch
def test_definitions_hold_the_contract():
    from physicsnemo_ops._core.dtypes import DType
    from physicsnemo_ops.ops.sdf import SDF_BUILD, SDF_QUERY, SIGNED_DISTANCE_FIELD
    from physicsnemo_ops.torch._spec import spec

    v, f = _tetra("cpu")
    q = torch.rand(4, 5, 3)
    # A frontend that casts takes int64 faces and points of any dtype; one that does not, not.
    SDF_BUILD.validate(spec(v), spec(f.long()), casts=True)
    with pytest.raises(TypeError, match="int32"):
        SDF_BUILD.validate(spec(v), spec(f.long()))
    st = sdf_build(v, f)
    described = SdfStructure(spec(st.vertices), spec(st.faces), spec(st.flags), ())
    SDF_QUERY.validate(described, spec(q.double()), casts=True)
    with pytest.raises(TypeError, match="dtype"):
        SDF_QUERY.validate(described, spec(q.double()))
    SIGNED_DISTANCE_FIELD.validate(spec(v.half()), spec(f.reshape(-1)), spec(q.half()))
    lead = (4, 5)
    assert SDF_QUERY.abstract_eval((4, 5, 3), DType.FLOAT32) == (
        (lead, DType.FLOAT32),
        ((*lead, 3), DType.FLOAT32),
        (lead, DType.INT64),
        (lead, DType.INT32),
    )
    one_shot = SIGNED_DISTANCE_FIELD.abstract_eval((4, 5, 3), DType.FLOAT16)
    assert one_shot == ((lead, DType.FLOAT16), ((*lead, 3), DType.FLOAT16), (lead, DType.INT64))
    out = signed_distance_field(v, f, q.double())
    assert [(tuple(t.shape), spec(t).dtype) for t in out] == list(
        SIGNED_DISTANCE_FIELD.abstract_eval(tuple(q.shape), DType.FLOAT64)
    )


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("sign", SIGNS)
def test_cpu_and_cuda_agree_on_same_structure(sign):
    """CPU and CUDA queries on the same structure agree: bitwise but for the sqrt."""
    v, f = meshes.make_car_mesh(5)
    st_cpu = sdf_build(_t(v, "cpu"), _t(f, "cpu"))
    st_gpu = _to_device(st_cpu, "cuda")
    rng = np.random.default_rng(11)
    q = _t(meshes.car_box_points(rng, 20_000), "cpu")
    for threshold in (0.5, 0.9):
        a = sdf_query(st_cpu, q, sign=sign, threshold=threshold, return_feature=True)
        b = sdf_query(st_gpu, q.cuda(), sign=sign, threshold=threshold, return_feature=True)
        b = tuple(t.cpu() for t in b)
        # Closest points, faces and features are bitwise equal. Distances agree to
        # 1 ulp: CPU torch.sqrt runs through MKL, which is not correctly rounded
        # on AVX-512 hosts.
        torch.testing.assert_close(a[0].abs(), b[0].abs(), rtol=torch.finfo(a[0].dtype).eps, atol=0)
        assert torch.equal(a[1], b[1])
        assert torch.equal(a[2], b[2])
        assert torch.equal(a[3], b[3])
        # Signs agree at both thresholds.
        assert torch.equal(torch.sign(a[0]), torch.sign(b[0]))


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
def test_exact_ties_pick_lowest_feature_then_lowest_face(device):
    """Equidistant faces resolve to the lowest feature dimension, then the lowest face id."""
    v, f = _tetra(device)
    st = sdf_build(v, f)
    q = torch.tensor([[0.2, -0.3, -0.3], [-1.0, -1.0, -1.0], [0.0, 0.0, 0.0]], device=device)
    sdf, cp, face, feat = sdf_query(st, q, return_feature=True)
    # Edge shared by faces 0 and 1 (feature 3 = edge from local vertex 2 to 0
    # of face 0), vertex 0 shared by faces 0, 1, 2 (reported on face 0).
    assert face.tolist() == [0, 0, 0]
    assert feat.tolist() == [3, 4, 4]
    assert torch.allclose(
        cp, torch.tensor([[0.2, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], device=device)
    )
    assert sdf[2].item() == 0.0


@pytest.mark.gpu
@pytest.mark.torch
def test_results_do_not_depend_on_query_count_or_order():
    """A query's result must not depend on how many queries share the call or their order."""
    v, f = meshes.make_car_mesh(4)
    st = sdf_build(_t(v, "cuda"), _t(f, "cuda"))
    rng = np.random.default_rng(13)
    q = _t(meshes.car_box_points(rng, 3000), "cuda")
    full = sdf_query(st, q, sign="winding_number", return_feature=True)
    head = sdf_query(st, q[:2999], sign="winding_number", return_feature=True)
    assert all(torch.equal(x[:2999], y) for x, y in zip(full, head, strict=True))
    small = q[:1000]
    a = sdf_query(st, small, return_feature=True)
    perm = torch.randperm(1000, generator=torch.Generator().manual_seed(3)).cuda()
    b = sdf_query(st, small[perm], return_feature=True)
    assert all(torch.equal(x[perm], y) for x, y in zip(a, b, strict=True))


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
def test_build_is_deterministic_and_counts_non_manifold_edges(device):
    v, f = meshes.make_car_mesh(4)
    a = sdf_build(_t(v, device), _t(f, device))
    b = sdf_build(_t(v, device), _t(f, device))
    assert all(torch.equal(x, y) for x, y in zip(_tensors(a), _tensors(b), strict=True))
    assert a.flags.tolist() == [0, 0, 0, 0]
    # A third face on an existing edge: non-manifold edge counted in flags[3].
    v3 = np.concatenate([v, [[0.0, 0.0, 5.0]]]).astype(np.float32)
    f3 = np.concatenate([f, [[f[0, 0], f[0, 1], len(v)]]]).astype(np.int32)
    c = sdf_build(_t(v3, device), _t(f3, device))
    assert c.flags[3].item() > 0 and c.flags[0].item() == 0


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("scale,offset", [(1e-3, 0.0), (1e3, 0.0), (1.0, 1e3), (1.0, -5e4)])
def test_coordinate_scale_and_offset(device, scale, offset):
    """Results must not depend on the absolute coordinate scale or offset."""
    v, f = meshes.uv_sphere(20, 40)
    rng = np.random.default_rng(14)
    q = (rng.random((3000, 3)) * 3 - 1.5).astype(np.float32)
    vv = (v * scale + offset).astype(np.float32)
    qq = (q * scale + offset).astype(np.float32)
    st = sdf_build(_t(vv, device), _t(f, device))
    sdf, _, face = sdf_query(st, _t(qq, device), sign="winding_number")
    r = np.linalg.norm(q, axis=-1)
    expected = (r - 1.0) * scale
    tol = 2e-2 * scale + 8 * np.finfo(np.float32).eps * abs(offset)
    np.testing.assert_allclose(sdf.cpu().numpy(), expected, atol=tol, rtol=0)
    away = np.abs(r - 1.0) > 0.05
    assert np.array_equal((sdf.cpu().numpy() < 0)[away], (r < 1.0)[away])
    assert (face >= 0).all()


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
def test_one_and_two_triangle_meshes(device):
    # physicsnemo's docstring example: one triangle in z = 0.
    v = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], device=device)
    f = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=device)
    q = torch.tensor([[0.5, 0.5, 0.5], [0.2, 0.2, -0.5], [2.0, 2.0, 0.0]], device=device)
    for sign in [*SIGNS, "none"]:
        sdf, _cp, face, feat = sdf_query(sdf_build(v, f), q, sign=sign, return_feature=True)
        assert face.tolist() == [0, 0, 0]
        # Above the hypotenuse (edge between local vertices 1 and 2 -> code 2),
        # below the interior, and in-plane beyond the hypotenuse midpoint.
        assert feat.tolist() == [2, 0, 2]
        expected = torch.tensor([0.5, 0.5, 3.0 / np.sqrt(2.0)], dtype=torch.float32, device=device)
        assert torch.allclose(sdf.abs(), expected)
    # Two coplanar triangles sharing an edge: the shared-edge closest point
    # reports the lower face, and the pseudo-normal sign agrees with a single
    # face normal (+z side positive).
    v2 = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]], device=device
    )
    f2 = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int32, device=device)
    q2 = torch.tensor([[0.5, 0.5, 0.3], [0.5, 0.5, -0.3]], device=device)
    sdf, _cp, face, feat = sdf_query(sdf_build(v2, f2), q2, return_feature=True)
    # The diagonal is edge 2->0 of face 0 (code 3); the tie with face 1 picks face 0.
    assert face.tolist() == [0, 0] and feat.tolist() == [3, 3]
    assert torch.allclose(sdf, torch.tensor([0.3, -0.3], device=device))


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
def test_isolated_degenerate_face_reports_its_segment(device):
    """physicsnemo's regression: a repeated-vertex face is the segment it spans."""
    v = torch.tensor(
        [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [100.0, 0.0, 0.0], [101.0, 0.0, 0.0], [100.0, 1.0, 0.0]],
        device=device,
    )
    f = torch.tensor([[0, 1, 1], [2, 3, 4]], dtype=torch.int32, device=device)
    q = torch.tensor([[4.5, 0.2, 0.0]], device=device)
    sdf, cp, face, feat = sdf_query(sdf_build(v, f), q, sign="winding_number", return_feature=True)
    assert abs(sdf.abs().item() - np.hypot(0.5, 0.2)) < 1e-6
    assert torch.allclose(cp, torch.tensor([[4.0, 0.0, 0.0]], device=device))
    assert face.item() == 0 and feat.item() == 5  # vertex 1 of the degenerate face


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
def test_winding_threshold_monotone_and_accuracy_agrees_with_exact(device):
    v, f = meshes.uv_sphere(20, 40, open_south=True)
    rng = np.random.default_rng(15)
    q = (rng.random((3000, 3)) * 3 - 1.5).astype(np.float32)
    st = sdf_build(_t(v, device), _t(f, device))
    inside = {}
    for thr in (0.3, 0.5, 0.7):
        inside[thr] = sdf_query(st, _t(q, device), sign="winding_number", threshold=thr)[0] < 0
    assert bool((inside[0.7] & ~inside[0.5]).sum() == 0) and bool(
        (inside[0.5] & ~inside[0.3]).sum() == 0
    )
    # Away from w = 0.5 (the open cap makes w fractional nearby) the default
    # accuracy and a much larger one both reproduce the exact sign.
    w = meshes.winding_number(v, f, q)
    decided = np.abs(w - 0.5) > 0.1
    for acc in (2.0, 1e3):
        got = sdf_query(st, _t(q, device), sign="winding_number", accuracy=acc)[0].cpu().numpy()
        assert np.array_equal((got < 0)[decided], (w > 0.5)[decided]), acc
    got = sdf_query(st, _t(q, device), sign="winding_number", accuracy=1e3)[0].cpu().numpy()
    assert np.mean((got < 0) == (w > 0.5)) > 0.995


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
def test_sign_none_is_unsigned_distance(device):
    st, q = _sphere_case(device, n=500)
    a = sdf_query(st, q, sign="none", return_feature=True)
    b = sdf_query(st, q, sign="pseudo_normal", return_feature=True)
    assert torch.equal(a[0], b[0].abs()) and all(
        torch.equal(x, y) for x, y in zip(a[1:], b[1:], strict=True)
    )
    v, f = _tetra(device)
    s1, _, _ = signed_distance_field(v, f, q, sign="none")
    assert (s1 >= 0).all()


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
def test_wrapper_robustness(device):
    """Differentiable vertices, stale/foreign structures, scalar types, one-shot errors."""
    v, f = _tetra(device)
    q = torch.tensor([[0.3, 0.3, 0.3], [1.0, 1.0, 1.0]], device=device)
    # Differentiable vertices upstream: the query backward reaches only points.
    vg = v.clone().requires_grad_(True)
    qg = q.clone().requires_grad_(True)
    sdf, cp, _ = signed_distance_field(vg, f, qg)
    (sdf.sum() + cp.sum()).backward()
    assert vg.grad is None and torch.isfinite(qg.grad).all()
    st = sdf_build(v, f)
    # Structure validation: non-contiguous tensor, wrong device, wrong dtype.
    bad = st._replace(vertices=st.vertices.t().contiguous().t())
    with pytest.raises(ValueError, match="contiguous"):
        sdf_query(bad, q)
    if device == "cuda":
        with pytest.raises(ValueError, match="another device"):
            sdf_query(_to_device(st, "cpu")._replace(vertices=st.vertices), q)
    with pytest.raises(TypeError):
        sdf_query(st._replace(faces=st.faces.to(torch.int64)), q)
    with pytest.raises(ValueError, match="flags"):
        sdf_query(st._replace(flags=st.flags[:-1]), q)
    if st.data:  # truncated backend data is rejected, not read
        with pytest.raises(ValueError, match="layout"):
            sdf_query(st._replace(data=st.data[:-1]), q)
    # Scalars: numpy / 0-d tensors accepted, NaN rejected.
    ref = sdf_query(st, q)
    got = sdf_query(
        st, q, max_dist=np.float32(10.0), accuracy=torch.tensor(2.0), threshold=np.float64(0.5)
    )
    assert all(torch.equal(x, y) for x, y in zip(ref, got, strict=True))
    with pytest.raises(ValueError):
        sdf_query(st, q, max_dist=float("nan"))
    # Non-contiguous points are accepted.
    qt = torch.randn(3, 5, device=device).t()
    assert sdf_query(st, qt)[0].shape == (5,)
    # One-shot: physicsnemo's error contract.
    for bad_faces in (
        torch.zeros(4, 4, dtype=torch.int32, device=device),
        torch.zeros(1, 2, 3, dtype=torch.int32, device=device),
        torch.zeros(7, dtype=torch.int32, device=device),
    ):
        with pytest.raises(ValueError):
            signed_distance_field(v, bad_faces, q)


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
def test_vmap_over_build(device):
    """vmap over the vertices builds one structure per mesh."""
    v, f = _tetra(device)
    batched = torch.vmap(lambda vv: sdf_build(vv, f))(torch.stack([v, 2.0 * v]))
    q = torch.rand(50, 3, generator=torch.Generator().manual_seed(4)).to(device) * 3 - 0.5
    for i, scale in enumerate((1.0, 2.0)):
        vertices, faces, flags, data = batched
        st = SdfStructure(vertices[i], faces[i], flags[i], tuple(t[i] for t in data))
        got = sdf_query(st, q, return_feature=True)
        ref = sdf_query(sdf_build(scale * v, f), q, return_feature=True)
        assert all(torch.equal(x, y) for x, y in zip(got, ref, strict=True))


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
def test_structures_are_shared_between_implementations(device, monkeypatch):
    """A structure built by one implementation is served when another one queries."""
    v, f = meshes.make_car_mesh(3)
    vt, ft = _t(v, device), _t(f, device)
    q = _t(meshes.car_box_points(np.random.default_rng(9), 400), device)
    st = sdf_build(vt, ft)
    with monkeypatch.context() as forced:
        forced.setenv(IMPL_ENV, "sdf=native")
        native_st = sdf_build(vt, ft)
        # The native query reads only the mesh: it serves any structure.
        crossed = sdf_query(st, q, sign="winding_number", return_feature=True)
    assert native_st.data == () and torch.equal(native_st.flags, st.flags)
    # A structure without data is left to the native query.
    native = sdf_query(native_st, q, sign="winding_number", return_feature=True)
    for out in (crossed, native):
        _assert_oracle(vt, ft, q, *out)


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("sign", [*SIGNS, "none"])
@pytest.mark.parametrize("mesh", ["tetra", "car"])
@pytest.mark.parametrize("n", [100, 5000])
def test_non_finite_query_points_miss(device, sign, mesh, n):
    """NaN / inf points are misses and leave every other query's result untouched."""
    if mesh == "tetra":
        v, f = meshes.tetrahedron()
        q = np.random.default_rng(15).random((n, 3)) * 2 - 0.5
    else:
        v, f = meshes.make_car_mesh(4)
        q = meshes.car_box_points(np.random.default_rng(15), n)
    st = sdf_build(_t(v, device), _t(f, device))
    q = _t(q.astype(np.float32), device)
    ref = sdf_query(st, q, sign=sign, return_feature=True)
    bad = torch.tensor([0, 1, 5, 33, 34, n - 1])
    qb = q.clone()
    qb[bad[0], 0] = math.nan
    qb[bad[1]] = math.inf
    qb[bad[2], 2] = -math.inf
    qb[bad[3], 1] = math.nan
    qb[bad[4]] = torch.tensor([math.nan, math.inf, 0.0])
    qb[bad[5], 1] = math.inf
    got = sdf_query(st, qb, sign=sign, return_feature=True)
    _miss_rows(got, bad)
    keep = torch.ones(n, dtype=torch.bool)
    keep[bad] = False
    keep = keep.to(device)
    assert all(torch.equal(x[keep], y[keep]) for x, y in zip(ref, got, strict=True))


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
def test_very_far_points_still_hit(device):
    """Points whose squared distance overflows float32: max_dist=inf must still not miss."""
    v, f = meshes.make_car_mesh(4)
    st = sdf_build(_t(v, device), _t(f, device))
    q = torch.tensor([[1e20, 0.0, 0.0], [0.0, -3e19, 1e19], [0.5, 0.5, 0.5]], device=device)
    for sign in [*SIGNS, "none"]:
        sdf, _cp, face, feat = sdf_query(st, q, sign=sign, return_feature=True)
        assert bool((face >= 0).all()) and bool((feat >= 0).all())
        # The distance is infinite; the face (and a pseudo-normal sign) is unspecified.
        assert sdf[0].abs().item() == math.inf and sdf[1].abs().item() == math.inf
    sdf, _, _ = sdf_query(st, q, sign="winding_number")
    assert sdf[0].item() == math.inf and sdf[1].item() == math.inf


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
def test_unreferenced_and_non_finite_vertices_do_not_change_results(device):
    v, f = meshes.make_car_mesh(4)
    q = _t(meshes.car_box_points(np.random.default_rng(16), 2000), device)
    ref_st = sdf_build(_t(v, device), _t(f, device))
    extra = np.array([[np.inf, 0.0, 0.0], [np.nan, 1.0, 1.0], [1e30, -1e30, 5.0]])
    v2 = np.concatenate([v, extra]).astype(np.float32)
    st = sdf_build(_t(v2, device), _t(f, device))
    assert torch.equal(st.flags, ref_st.flags)
    for sign in [*SIGNS, "none"]:
        ref = sdf_query(ref_st, q, sign=sign, return_feature=True)
        got = sdf_query(st, q, sign=sign, return_feature=True)
        assert all(torch.equal(x, y) for x, y in zip(ref, got, strict=True)), sign
    # A face with a non-finite vertex is degenerate; every query still hits.
    f3 = np.concatenate([f, [[0, 1, len(v)]]]).astype(np.int32)
    st3 = sdf_build(_t(v2, device), _t(f3, device))
    assert st3.flags[1].item() == 1
    sdf, _, face = sdf_query(st3, q, sign="none")
    assert bool(torch.isfinite(sdf).all()) and bool((face >= 0).all())


@pytest.mark.gpu
@pytest.mark.torch
def test_cpu_and_cuda_builds_agree_with_non_finite_vertices():
    v, f = meshes.make_car_mesh(4)
    v2 = np.concatenate([v, [[np.inf, 0.0, 0.0], [np.nan, 0.0, 0.0]]]).astype(np.float32)
    f2 = np.concatenate([f, [[0, 1, len(v)], [2, 3, len(v) + 1]]]).astype(np.int32)
    a = sdf_build(_t(v2, "cpu"), _t(f2, "cpu"))
    b = sdf_build(_t(v2, "cuda"), _t(f2, "cuda"))
    assert torch.equal(a.flags, b.flags.cpu())
    q = _t(meshes.car_box_points(np.random.default_rng(17), 2000), "cuda")
    from_cpu = sdf_query(_to_device(a, "cuda"), q, sign="none")[0]
    from_cuda = sdf_query(b, q, sign="none")[0]
    torch.testing.assert_close(from_cpu, from_cuda, atol=1e-5, rtol=0, equal_nan=True)


@pytest.mark.torch
@pytest.mark.parametrize("device", DEVICES)
def test_boundary_edges_counted_in_flags(device):
    v, f = meshes.uv_sphere(20, 40)
    closed = sdf_build(_t(v, device), _t(f, device))
    assert closed.flags[2].item() == 0
    vo, fo = meshes.uv_sphere(20, 40, open_south=True)
    opened = sdf_build(_t(vo, device), _t(fo, device))
    assert opened.flags[2].item() > 0 and opened.flags[3].item() == 0
    # Unwelded (every face owns its vertices): every edge is a boundary edge.
    vs = v[f.reshape(-1)].astype(np.float32)
    fs = np.arange(vs.shape[0], dtype=np.int32).reshape(-1, 3)
    unwelded = sdf_build(_t(vs, device), _t(fs, device))
    assert unwelded.flags[2].item() == 3 * fs.shape[0]


@pytest.mark.torch
@pytest.mark.gpu
class TestSdfTriton:
    """Direct parity between the Triton grid kernel and the native torch reference."""

    @staticmethod
    def _run_both(vertices, faces, points, *, max_dist=math.inf, sign_mode=1):
        from physicsnemo_ops.torch import _sdf_native, _triton

        if not _triton.available():
            pytest.skip("Triton unavailable")
        from physicsnemo_ops.torch._triton import sdf as triton_sdf

        tri = triton_sdf.query(points, vertices, faces, max_dist, sign_mode)
        ref = _sdf_native.query(points, vertices, faces, max_dist, sign_mode, 0.5)
        return tri, ref

    @pytest.mark.parametrize("sign_mode", [0, 1])
    def test_l_prism_and_far_outside_parity(self, sign_mode):
        v, f = meshes.l_prism()
        vt, ft = _t(v, "cuda"), _t(f, "cuda")
        rng = np.random.default_rng(7)
        near = rng.uniform(-2.0, 2.0, size=(512, 3)).astype(np.float32)
        far = rng.uniform(10.0, 25.0, size=(128, 3)).astype(np.float32)
        q = _t(np.concatenate([near, far], axis=0), "cuda")

        (s_t, c_t, f_t, feat_t), (s_r, c_r, f_r, feat_r) = self._run_both(
            vt, ft, q, sign_mode=sign_mode
        )
        torch.testing.assert_close(s_t, s_r, atol=1e-5, rtol=1e-5, equal_nan=True)
        torch.testing.assert_close(c_t, c_r, atol=1e-5, rtol=1e-5, equal_nan=True)
        assert torch.equal(f_t, f_r)
        assert torch.equal(feat_t, feat_r)

    def test_max_dist_misses_match_native(self):
        v, f = meshes.uv_sphere(12, 24)
        vt, ft = _t(v, "cuda"), _t(f, "cuda")
        q = torch.rand(1024, 3, device="cuda") * 4.0 - 2.0

        (s_t, c_t, f_t, _feat_t), (s_r, c_r, f_r, _feat_r) = self._run_both(
            vt, ft, q, max_dist=0.25, sign_mode=1
        )
        assert (f_t == -1).any()
        assert torch.equal(f_t == -1, f_r == -1)
        torch.testing.assert_close(s_t, s_r, atol=1e-5, rtol=1e-5, equal_nan=True)
        torch.testing.assert_close(c_t, c_r, atol=1e-5, rtol=1e-5, equal_nan=True)

    def test_empty_queries_and_faces(self):
        from physicsnemo_ops.torch import _triton

        if not _triton.available():
            pytest.skip("Triton unavailable")
        from physicsnemo_ops.torch._triton import sdf as triton_sdf

        v, f = _tetra("cuda")
        empty_q = torch.empty((0, 3), dtype=torch.float32, device="cuda")
        tri, ref = self._run_both(v, f, empty_q, sign_mode=1)
        for a, b in zip(tri, ref, strict=True):
            assert a.shape == b.shape and a.dtype == b.dtype

        empty_f = torch.empty((0, 3), dtype=torch.int32, device="cuda")
        q = torch.rand(8, 3, device="cuda")
        tri = triton_sdf.query(q, v, empty_f, math.inf, 1)
        assert (tri[2] == -1).all() and torch.isnan(tri[0]).all()
