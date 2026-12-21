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
Op specs for the conformance suite (``tests/test_conformance.py``).

Every torch op with an implementation table (``Dispatch``) declares one
``OpSpec``: how to build its inputs, an independent reference, and which
transforms it supports. The suite then checks every implementation against
the same contract (results, opcheck, gradients, torch.compile static and
dynamic, inline-vs-opaque, vmap, no host syncs in dispatch, PNO_IMPL forcing).
Adding an op = adding a spec here.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

import torch


@dataclass
class Case:
    """One input set: positional args of the public op."""

    id: str
    args: tuple[Any, ...]


@dataclass
class OpSpec:
    """
    What the conformance suite needs to know about one op.

    Attributes
    ----------
    name : str
        Op name (``PNO_IMPL`` key, test ids).
    module : str
        ``physicsnemo_ops.torch.<module>`` holding the op.
    public : str
        Public function name in that module.
    custom_op : str
        Custom-op object name in that module.
    impls : str
        Dispatch table name in that module.
    prep : Callable
        Maps the public args to the implementations' (validated) args.
    cases : Callable
        ``cases(device) -> list[Case]``.
    reference : Callable
        ``reference(*args) -> output(s)``, independent of the implementations.
    check : Callable
        ``check(out, ref, case)`` raises on a mismatch.
    grad_case : Callable or None
        ``grad_case(device) -> (args, differentiable arg indices)`` in
        float64, or None for non-differentiable ops.
    vmap_cases : Callable or None
        ``vmap_cases(device) -> list[(in_dims, args)]``.
    opcheck_cases : Callable or None
        Cases for ``torch.library.opcheck``, which needs bitwise-repeatable
        outputs (defaults to ``cases``; ops with order-dependent float sums
        pass inputs whose sums are exact in any order).
    op_args : Callable
        Maps the public op's args to the custom op's (identity by default).
    vmap_check : Callable or None
        ``vmap_check(batched, looped, args)``; default: exactly equal.
    label : str
        Test-id label, when several public functions share one table
        (defaults to ``name``).
    call : Callable or None
        Positional adapter for a public function with keyword-only
        arguments (defaults to the public function).
    """

    name: str
    module: str
    public: str
    custom_op: str
    impls: str
    prep: Callable[..., tuple[Any, ...]]
    cases: Callable[[str], list[Case]]
    reference: Callable[..., Any]
    check: Callable[[Any, Any, Case], None]
    grad_case: Callable[[str], tuple[tuple[Any, ...], Sequence[int]]] | None = None
    vmap_cases: Callable[[str], list[tuple[tuple[Any, ...], tuple[Any, ...]]]] | None = None
    opcheck_cases: Callable[[str], list[Case]] | None = None
    op_args: Callable[..., tuple[Any, ...]] = lambda *args: args
    vmap_check: Callable[[Any, Any, tuple[Any, ...]], None] | None = None
    label: str = ""
    call: Callable[..., Any] | None = None

    def __post_init__(self):
        self.label = self.label or self.name

    def mod(self):
        """Import the op's torch module."""
        import importlib

        return importlib.import_module(f"physicsnemo_ops.torch.{self.module}")


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


# ------------------------------------------------------------ scatter (sum)

_SEGMENTS = 13


def _segment_sum_prep(data, segment_ids, num_segments, init=None):
    from physicsnemo_ops.torch._dispatch import contiguous_args

    return contiguous_args(data, segment_ids, num_segments, init)


def _segment_sum_cases(device: str) -> list[Case]:
    g = _gen(0)
    ids = torch.randint(0, _SEGMENTS, (257,), generator=g)
    cases = []
    for dtype in (torch.float32, torch.float64, torch.float16, torch.int32, torch.int64):
        if dtype.is_floating_point:
            data = torch.randn(257, 5, generator=g).to(dtype)
        else:
            data = torch.randint(-50, 50, (257, 5), generator=g).to(dtype)
        cases.append(Case(f"{dtype}".removeprefix("torch."), (data, ids, _SEGMENTS)))
    data = torch.randn(257, 2, 3, generator=g)
    init = torch.randn(_SEGMENTS, 2, 3, generator=g)
    cases.append(Case("init-3d", (data, ids.int(), _SEGMENTS, init)))
    cases.append(Case("empty", (torch.empty(0, 4), ids[:0], _SEGMENTS)))
    return [
        Case(c.id, tuple(a.to(device) if isinstance(a, torch.Tensor) else a for a in c.args))
        for c in cases
    ]


def _segment_sum_opcheck_cases(device: str) -> list[Case]:
    # Integer-valued floats sum exactly in any order.
    return [
        Case(c.id, (c.args[0].round(), *c.args[1:]) if c.args[0].is_floating_point() else c.args)
        for c in _segment_sum_cases(device)
    ]


def _segment_sum_reference(data, segment_ids, num_segments, init=None):
    from support import oracles

    out = torch.from_numpy(oracles.segment_sum(data.double(), segment_ids, num_segments))
    return out if init is None else out + init.cpu().double()


def _segment_sum_check(out, ref, case):
    assert out.dtype == case.args[0].dtype and out.shape == ref.shape
    tol = {torch.float16: 1e-2, torch.float32: 1e-5}.get(out.dtype, 1e-12)
    torch.testing.assert_close(out.cpu().double(), ref, rtol=tol, atol=tol)


def _segment_sum_grad_case(device):
    g = _gen(1)
    data = torch.randn(40, 3, generator=g, dtype=torch.float64, device="cpu").to(device)
    ids = torch.randint(0, 6, (40,), generator=g).to(device)
    init = torch.randn(6, 3, generator=g, dtype=torch.float64).to(device)
    return (data, ids, 6, init), (0, 3)


def _segment_sum_vmap_cases(device):
    g = _gen(2)
    data = torch.randn(4, 30, 3, generator=g).to(device)
    ids = torch.randint(0, 5, (30,), generator=g).to(device)
    return [((0, None, None), (data, ids, 5))]


SEGMENT_SUM = OpSpec(
    name="scatter_sum",
    module="scatter",
    public="scatter",
    custom_op="_scatter_sum_op",
    impls="scatter_sum_impls",
    prep=_segment_sum_prep,
    cases=_segment_sum_cases,
    reference=_segment_sum_reference,
    check=_segment_sum_check,
    grad_case=_segment_sum_grad_case,
    vmap_cases=_segment_sum_vmap_cases,
    opcheck_cases=_segment_sum_opcheck_cases,
)


# --------------------------------------------------------------------- knn


def _knn_prep(points, queries, k):
    from physicsnemo_ops.torch.knn import _flatten_batch, _validate

    _validate(points, queries, k)
    pts, qry, _ = _flatten_batch(points, queries)
    return pts, qry, k


def _knn_cases(device: str) -> list[Case]:
    g = _gen(3)
    pts = torch.rand(700, 3, generator=g)
    pts[350:] = pts[:350]  # exact duplicate points: ties
    pts[7] = float("nan")  # never matched
    qry = torch.rand(120, 3, generator=g)
    cases = [
        Case("k8", (pts, qry, 8)),
        Case("k1", (pts, qry, 1)),
        Case(
            "k32-batched",
            (torch.rand(3, 500, 3, generator=g), torch.rand(3, 90, 3, generator=g), 32),
        ),
        Case("n-below-k", (pts[:5], qry, 8)),
        Case("empty-cloud", (pts[:0], qry, 4)),
    ]
    return [
        Case(c.id, tuple(a.to(device) if isinstance(a, torch.Tensor) else a for a in c.args))
        for c in cases
    ]


def _knn_reference(points, queries, k):
    from support import oracles

    return oracles.knn(points, queries, k)


def _knn_check(out, ref, case):
    idx, dist = out
    ref_idx, ref_dist = ref
    assert idx.dtype == torch.int32 and dist.dtype == torch.float32
    np.testing.assert_array_equal(idx.cpu().numpy(), ref_idx)
    # Within an ulp of the float32 reference.
    np.testing.assert_allclose(dist.cpu().numpy(), ref_dist, rtol=1e-6, atol=1e-9)


def _knn_vmap_cases(device):
    g = _gen(4)
    pts = torch.rand(2, 300, 3, generator=g).to(device)
    qry = torch.rand(2, 50, 3, generator=g).to(device)
    return [((0, 0, None), (pts, qry, 4))]


KNN = OpSpec(
    name="knn",
    module="knn",
    public="knn",
    custom_op="_knn_op",
    impls="knn_impls",
    prep=_knn_prep,
    cases=_knn_cases,
    reference=_knn_reference,
    check=_knn_check,
    vmap_cases=_knn_vmap_cases,
)

# ------------------------------------------------- farthest_point_sampling


def _fps_prep(points, num_samples, start=None):
    from physicsnemo_ops.torch.farthest_point_sampling import _flatten_batch, _validate

    _validate(points, num_samples, start)
    pts, st = _flatten_batch(points, start)
    return pts, num_samples, st


def _fps_cases(device: str) -> list[Case]:
    g = _gen(11)
    pts = torch.rand(600, 3, generator=g)
    pts[300:] = pts[:300]  # exact duplicate points: ties
    cases = [
        Case("k64", (pts, 64)),
        Case("k1", (pts, 1)),
        Case("all-points", (pts[:400].contiguous(), 400)),
        Case("batched-2d", (torch.rand(2, 3, 200, 2, generator=g), 50)),
        Case(
            "batched-start",
            (
                torch.rand(2, 3, 200, 3, generator=g),
                40,
                torch.randint(0, 200, (2, 3), dtype=torch.int32, generator=g),
            ),
        ),
        Case(
            "large-3d",
            (torch.rand(9000, 3, generator=g), 48, torch.tensor(1234, dtype=torch.int64)),
        ),  # the grid kernel's size, with an explicit start
        Case("empty-batch", (torch.rand(0, 20, 3, generator=g), 5)),
    ]
    return [
        Case(c.id, tuple(a.to(device) if isinstance(a, torch.Tensor) else a for a in c.args))
        for c in cases
    ]


def _fps_reference(points, num_samples, start=None):
    from support import oracles

    return oracles.farthest_point_sampling(points, num_samples, start)


def _fps_check(out, ref, case):
    assert out.dtype == torch.int32
    np.testing.assert_array_equal(out.cpu().numpy(), ref)


def _fps_vmap_cases(device):
    g = _gen(12)
    pts = torch.rand(3, 300, 3, generator=g).to(device)
    st = torch.tensor([5, 100, 299], dtype=torch.int32, device=device)
    return [
        ((0, None), (pts, 20)),
        ((1, None), (pts.transpose(0, 1).contiguous(), 20)),
        ((0, None, 0), (pts, 20, st)),
        ((0, None, None), (pts, 20, st[0])),
    ]


FARTHEST_POINT_SAMPLING = OpSpec(
    name="farthest_point_sampling",
    module="farthest_point_sampling",
    public="farthest_point_sampling",
    custom_op="_farthest_point_sampling_op",
    impls="farthest_point_sampling_impls",
    prep=_fps_prep,
    cases=_fps_cases,
    reference=_fps_reference,
    check=_fps_check,
    vmap_cases=_fps_vmap_cases,
)

# ----------------------------------------------------------- radius_search


def _radius_op_args(points, queries, radius, max_neighbors, sample="points"):
    from physicsnemo_ops.ops.radius_search import sample_mode_code

    return points, queries, radius, max_neighbors, sample_mode_code(sample)


def _radius_prep(*args):
    from physicsnemo_ops.torch.radius_search import _validate_and_normalize

    points, queries, radius, max_neighbors, mode = _radius_op_args(*args)
    pts, qry, _ = _validate_and_normalize(points, queries, radius, max_neighbors)
    return pts, qry, radius, max_neighbors, mode


def _radius_cases(device: str) -> list[Case]:
    g = _gen(5)
    pts = torch.rand(900, 3, generator=g)
    pts[450:] = pts[:450]  # duplicates
    pts[3] = float("nan")  # never a hit
    qry = torch.rand(150, 3, generator=g)
    batched = (torch.rand(2, 600, 3, generator=g), torch.rand(2, 80, 3, generator=g))
    cases = [
        Case("unsaturated-points", (pts, qry, 0.08, 64)),
        Case("saturated-points", (pts, qry, 0.3, 16)),
        Case("saturated-volume", (pts, qry, 0.3, 16, "volume")),
        Case("volume-k128", (pts, qry, 0.6, 128, "volume")),
        Case("batched", (*batched, 0.2, 8)),
        Case("empty-cloud", (pts[:0], qry, 0.2, 4)),
    ]
    return [
        Case(c.id, tuple(a.to(device) if isinstance(a, torch.Tensor) else a for a in c.args))
        for c in cases
    ]


def _radius_reference(points, queries, radius, max_neighbors, sample="points"):
    # Only what every implementation must agree on (saturated samples differ
    # by design between implementations): the hit set of each query.
    return points, queries, radius, max_neighbors


def _radius_check(out, ref, case):
    from support.radius_ref import assert_matches_reference

    indices, counts = out
    points, queries, radius, max_neighbors = ref
    assert_matches_reference(points, queries, indices, counts, radius, max_neighbors)


def _radius_vmap_cases(device):
    g = _gen(6)
    pts = torch.rand(3, 400, 3, generator=g).to(device)
    qry = torch.rand(3, 60, 3, generator=g).to(device)
    return [((0, 0, None, None), (pts, qry, 0.2, 8))]


def _radius_vmap_check(batched, looped, args):
    # Counts match exactly; samples of saturated queries may differ between
    # batched and looped calls, so check each cloud against the contract instead.
    from support.radius_ref import assert_matches_reference

    torch.testing.assert_close(batched[1], looped[1])
    points, queries, radius, max_neighbors = args[:4]
    assert_matches_reference(points, queries, *batched, radius, max_neighbors)


def _radius_public(points, queries, radius, max_neighbors, sample="points"):
    from physicsnemo_ops.torch import radius_search

    return radius_search(points, queries, radius, max_neighbors, sample=sample)


RADIUS_SEARCH = OpSpec(
    call=_radius_public,
    name="radius_search",
    module="radius_search",
    public="radius_search",
    custom_op="_radius_search_op",
    impls="radius_search_impls",
    prep=_radius_prep,
    cases=_radius_cases,
    reference=_radius_reference,
    check=_radius_check,
    vmap_cases=_radius_vmap_cases,
    op_args=_radius_op_args,
    vmap_check=_radius_vmap_check,
)


# ------------------------------------------------------- radius_search_csr


def _radius_csr_prep(points, queries, radius):
    from physicsnemo_ops.torch.radius_search import _validate_and_normalize_csr

    pts, qry = _validate_and_normalize_csr(points, queries, radius)
    return pts, qry, float(radius)


def _radius_csr_cases(device: str) -> list[Case]:
    g = _gen(15)
    pts = torch.rand(900, 3, generator=g)
    pts[450:] = pts[:450]  # duplicates
    pts[3] = float("nan")  # never a hit
    qry = torch.rand(150, 3, generator=g)
    batched = (torch.rand(2, 600, 3, generator=g), torch.rand(2, 80, 3, generator=g))
    cases = [
        Case("sparse", (pts, qry, 0.08)),
        Case("dense", (pts, qry, 0.25)),
        Case("batched", (*batched, 0.2)),
        Case("empty-cloud", (pts[:0], qry, 0.2)),
        Case("2d", (torch.rand(700, 2, generator=g), torch.rand(90, 2, generator=g), 0.1)),
        Case("5d", (torch.rand(400, 5, generator=g), torch.rand(60, 5, generator=g), 0.5)),
    ]
    return [
        Case(c.id, tuple(a.to(device) if isinstance(a, torch.Tensor) else a for a in c.args))
        for c in cases
    ]


def _radius_csr_reference(points, queries, radius):
    return points, queries, radius


def _radius_csr_check(out, ref, case):
    from support.radius_ref import assert_csr_matches_reference

    indices, offsets = out
    points, queries, radius = ref
    assert_csr_matches_reference(points, queries, indices, offsets, radius)


def _radius_csr_opcheck_cases(device: str) -> list[Case]:
    # Well-separated points so each query hits at most one point and neighbor
    # order is unique (opcheck requires bitwise-identical eager vs traced output).
    pts = torch.arange(20, dtype=torch.float32, device=device)[:, None] * torch.tensor(
        [1.0, 0.0, 0.0], device=device
    )
    qry = pts[::2] + torch.tensor([0.1, 0.0, 0.0], device=device)
    return [Case("unique-hits", (pts, qry, 0.25))]


RADIUS_SEARCH_CSR = OpSpec(
    name="radius_search_csr",
    module="radius_search",
    public="radius_search_csr",
    custom_op="_radius_search_csr_op",
    impls="radius_search_csr_impls",
    prep=_radius_csr_prep,
    cases=_radius_csr_cases,
    opcheck_cases=_radius_csr_opcheck_cases,
    reference=_radius_csr_reference,
    check=_radius_csr_check,
)

# ------------------------------------------------------ scatter (min / max)


def _to(device, cases):
    return [
        Case(c.id, tuple(a.to(device) if isinstance(a, torch.Tensor) else a for a in c.args))
        for c in cases
    ]


def _segment_reduce_spec(kind: str) -> OpSpec:
    def op_args(data, segment_ids, num_segments, init=None):
        from physicsnemo_ops.ops.scatter import MAX_OP_CODE, MIN_OP_CODE
        from physicsnemo_ops.torch._dispatch import contiguous_args

        # The forward-only op takes no init: the public function applies it.
        code = MIN_OP_CODE if kind == "min" else MAX_OP_CODE
        return contiguous_args(data, segment_ids, num_segments, code)

    def call(data, segment_ids, num_segments, init=None):
        from physicsnemo_ops.torch import scatter

        return scatter(data, segment_ids, num_segments, init, reduce=kind)

    def cases(device):
        g = _gen(7)
        ids = torch.randint(0, _SEGMENTS - 2, (211,), generator=g)  # 2 empty segments
        out = []
        for dtype in (torch.float32, torch.float64, torch.int32, torch.int64):
            if dtype.is_floating_point:
                data = torch.randn(211, 4, generator=g).to(dtype)
                data[::17] = torch.inf if kind == "max" else -torch.inf
            else:
                info = torch.iinfo(dtype)
                data = torch.randint(-1000, 1000, (211, 4), generator=g).to(dtype)
                data[::19] = info.max if kind == "max" else info.min  # extremes
            out.append(Case(f"{dtype}".removeprefix("torch."), (data, ids, _SEGMENTS)))
        data = torch.randn(211, 2, 3, generator=g)
        init = torch.randn(_SEGMENTS, 2, 3, generator=g)
        out.append(Case("init-3d", (data, ids.int(), _SEGMENTS, init)))
        out.append(Case("empty", (torch.empty(0, 3), ids[:0], 4)))
        return _to(device, out)

    def reference(data, segment_ids, num_segments, init=None):
        from support import oracles

        return torch.from_numpy(oracles.segment_reduce(kind, data, segment_ids, num_segments, init))

    def check(out, ref, case):
        assert out.dtype == case.args[0].dtype and out.shape == ref.shape
        torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)  # min/max are exact

    def vmap_cases(device):
        g = _gen(8)
        data = torch.randn(3, 40, 2, generator=g).to(device)
        ids = torch.randint(0, 6, (40,), generator=g).to(device)
        return [((0, None, None), (data, ids, 6))]

    return OpSpec(
        call=call,
        name="scatter_extremum",
        label=f"scatter_{kind}",
        module="scatter",
        public="scatter",
        custom_op="_scatter_extremum_op",
        impls="scatter_extremum_impls",
        prep=op_args,
        op_args=op_args,
        cases=cases,
        reference=reference,
        check=check,
        vmap_cases=vmap_cases,
    )


SEGMENT_MIN = _segment_reduce_spec("min")
SEGMENT_MAX = _segment_reduce_spec("max")

# ------------------------------------------------------- CSR reductions


def _csr_cases(device: str, dtypes) -> list[Case]:
    g = _gen(9)
    lengths = torch.tensor([3, 0, 5, 1, 0, 7, 2, 9, 4])  # with empty segments
    offsets = torch.cat([torch.zeros(1, dtype=torch.long), lengths.cumsum(0)])
    e = int(offsets[-1])
    out = []
    for dtype in dtypes:
        if dtype.is_floating_point:
            values = torch.randn(e, 3, generator=g).to(dtype)
        else:
            values = torch.randint(-9, 9, (e, 3), generator=g).to(dtype)  # ties
        out.append(Case(f"{dtype}".removeprefix("torch."), (values, offsets)))
    out.append(Case("3d-int32-offsets", (torch.randn(e, 2, 2, generator=g), offsets.int())))
    out.append(Case("no-elements", (torch.empty(0, 2), torch.zeros(4, dtype=torch.long))))
    out.append(Case("no-segments", (torch.empty(0, 2), torch.zeros(1, dtype=torch.long))))
    return _to(device, out)


_ALL_FLOATS = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_CMP = (torch.float32, torch.float64, torch.int32, torch.int64)


def _csr_spec(kind: str) -> OpSpec:
    from physicsnemo_ops.ops.segment_csr import CSR_OP_CODES

    code = CSR_OP_CODES[kind]
    extremum = kind in ("min", "max")
    public = f"segment_csr_{kind}"
    dtypes = {"sum": (*_ALL_FLOATS, torch.int32, torch.int64), "min": _CMP, "max": _CMP}.get(
        kind, _ALL_FLOATS
    )

    def op_args(values, offsets, extra=None):
        if extremum:
            return values, offsets, code
        return values, offsets, code, extra or 0

    def prep(*args):
        from physicsnemo_ops.torch._dispatch import contiguous_args

        return contiguous_args(*op_args(*args))

    def cases(device):
        base = _csr_cases(device, dtypes)
        if extremum:  # return the indices too
            return [Case(c.id, (*c.args, True)) for c in base]
        if kind == "var":
            return [*base, *(Case(f"{c.id}-ddof1", (*c.args, 1)) for c in base[-3:])]
        return base

    def reference(values, offsets, extra=None):
        from support import oracles

        ddof = extra if kind == "var" and extra else 0
        exact = values if not values.is_floating_point() else values.double()  # numpy: no bf16
        out = torch.from_numpy(oracles.segment_reduce_csr(kind, exact, offsets, ddof))
        if not extremum:
            return out
        # Lowest index on ties, -1 for empty segments.
        x, cuts = exact.cpu(), offsets.cpu().long().tolist()
        arg = torch.full(out.shape, -1, dtype=torch.int32)
        for s in range(len(cuts) - 1):
            seg = x[cuts[s] : cuts[s + 1]]
            if seg.shape[0]:
                arg[s] = cuts[s] + (seg == out[s]).int().argmax(0)
        return out, arg

    def check(out, ref, case):
        if extremum:
            (out, arg), (ref, ref_arg) = out, ref
            torch.testing.assert_close(arg.cpu(), ref_arg, rtol=0, atol=0)
        assert out.dtype == case.args[0].dtype and out.shape == ref.shape
        tol = {torch.float16: 2e-3, torch.bfloat16: 2e-2, torch.float32: 1e-5}.get(out.dtype, 1e-10)
        torch.testing.assert_close(out.cpu().double(), ref.double(), rtol=tol, atol=tol)

    def grad_case(device):
        g = _gen(10)
        offsets = torch.tensor([0, 3, 3, 8, 12]).to(device)
        values = torch.randn(12, 2, generator=g, dtype=torch.float64).to(device)
        return ((values, offsets, 1) if kind == "var" else (values, offsets)), (0,)

    def vmap_cases(device):
        g = _gen(11)
        offsets = torch.tensor([0, 4, 4, 9]).to(device)
        values = torch.randn(3, 9, 2, generator=g).to(device)
        return [((0, None), (values, offsets))]

    def call(values, offsets, extra=None):
        from physicsnemo_ops.torch import segment_csr

        if extremum:
            return segment_csr(values, offsets, reduce=kind, return_indices=bool(extra))
        return segment_csr(values, offsets, reduce=kind, ddof=extra or 0)

    return OpSpec(
        call=call,
        name="segment_csr_extremum" if extremum else "segment_csr",
        label=public,
        module="segment_csr",
        public="segment_csr",
        custom_op="_segment_csr_extremum_op" if extremum else "_segment_csr_op",
        impls="csr_extremum_impls" if extremum else "csr_impls",
        prep=prep,
        cases=cases,
        reference=reference,
        check=check,
        grad_case=grad_case,
        vmap_cases=vmap_cases,
        op_args=op_args,
    )


CSR_SPECS = [_csr_spec(k) for k in ("sum", "mean", "var", "min", "max")]

# ------------------------------------------------- unique_rows / lookup_rows


def _rows_cases(device: str) -> list[Case]:
    g = _gen(12)
    out = []
    for dtype, c, bound in ((torch.int64, 2, 40), (torch.int32, 3, 9), (torch.int64, 1, 5)):
        rows = torch.randint(0, bound, (300, c), generator=g).to(dtype)
        out.append(Case(f"{dtype}".removeprefix("torch.") + f"-c{c}", (rows, bound)))
    out.append(Case("empty", (torch.empty(0, 2, dtype=torch.int64), 7)))
    return _to(device, out)


def _unique_op_args(rows, bound, sorted=True, inverse=False, counts=False, trim=True):
    return rows, bound, sorted, inverse, counts


def _unique_prep(*args):
    from physicsnemo_ops.torch.unique_rows import _prepare_unique

    return _prepare_unique(*_unique_op_args(*args))


def _unique_cases(device):
    return [Case(c.id, (*c.args, True, True, True, False)) for c in _rows_cases(device)]


def _unique_reference(rows, bound, *_):
    unique, inverse, counts = torch.unique(
        rows.cpu(), dim=0, return_inverse=True, return_counts=True
    )
    return unique, inverse.int(), counts.int()  # the op returns int32


def _unique_check(out, ref, case):
    unique, inverse, counts, n_unique = (t.cpu() for t in out)
    ref_unique, ref_inverse, ref_counts = ref
    k = int(n_unique.item())
    assert k == ref_unique.shape[0] and n_unique.dtype == torch.int32
    assert unique.shape == case.args[0].shape and unique.dtype == case.args[0].dtype
    torch.testing.assert_close(unique[:k], ref_unique, rtol=0, atol=0)
    assert not unique[k:].any() and not counts[k:].any()  # zero tails
    torch.testing.assert_close(inverse, ref_inverse, rtol=0, atol=0)
    torch.testing.assert_close(counts[:k], ref_counts, rtol=0, atol=0)


def _unique_public(rows, bound, sorted=True, inverse=False, counts=False, trim=False):
    from physicsnemo_ops.torch import unique_rows

    return unique_rows(
        rows, bound, sorted=sorted, return_inverse=inverse, return_counts=counts, trim=trim
    )


UNIQUE_ROWS = OpSpec(
    call=_unique_public,
    name="unique_rows",
    module="unique_rows",
    public="unique_rows",
    custom_op="_unique_rows_op",
    impls="unique_rows_impls",
    prep=_unique_prep,
    cases=_unique_cases,
    reference=_unique_reference,
    check=_unique_check,
    op_args=_unique_op_args,
)


def _lookup_prep(reference, queries, bound, canonicalize=False):
    from physicsnemo_ops.torch.unique_rows import _prepare_lookup

    return _prepare_lookup(reference, queries, bound, canonicalize)


def _lookup_cases(device):
    g = _gen(13)
    out = []
    for c in _rows_cases("cpu"):
        rows, bound = c.args
        reference = rows[: rows.shape[0] // 2]  # with duplicate rows
        queries = torch.cat([rows, rows.flip(1), rows[:5] + bound, -rows[:5] - 1])  # misses
        queries = queries[torch.randperm(queries.shape[0], generator=g)]
        out.extend(
            Case(f"{c.id}-canon{int(canon)}", (reference, queries, bound, canon))
            for canon in (False, True)
        )
    return _to(device, out)


def _lookup_reference(reference, queries, bound, canonicalize=False):
    if canonicalize:
        reference, queries = reference.sort(1).values, queries.sort(1).values
    present = {tuple(r) for r in reference.cpu().tolist()}
    return reference.cpu(), [tuple(q) in present for q in queries.cpu().tolist()], queries.cpu()


def _lookup_check(out, ref, case):
    reference, present, queries = ref
    assert out.dtype == torch.int32 and out.shape == (queries.shape[0],)
    out = out.cpu()
    assert (out >= 0).tolist() == present
    hits = out >= 0
    torch.testing.assert_close(reference[out[hits].long()], queries[hits], rtol=0, atol=0)


def _lookup_opcheck_cases(device):
    # With duplicate reference rows the reported index is not unique: opcheck
    # needs repeatable outputs.
    out = []
    for c in _lookup_cases(device):
        reference, _, _, canonicalize = c.args
        key = reference.sort(1).values if canonicalize else reference
        out.append(Case(c.id, (torch.unique(key, dim=0), *c.args[1:])))
    return out


def _lookup_public(reference, queries, bound, canonicalize=False):
    from physicsnemo_ops.torch import lookup_rows

    return lookup_rows(reference, queries, bound, canonicalize=canonicalize)


LOOKUP_ROWS = OpSpec(
    call=_lookup_public,
    name="lookup_rows",
    module="unique_rows",
    public="lookup_rows",
    custom_op="_lookup_rows_op",
    impls="lookup_rows_impls",
    prep=_lookup_prep,
    cases=_lookup_cases,
    reference=_lookup_reference,
    check=_lookup_check,
    opcheck_cases=_lookup_opcheck_cases,
)

# ------------------------------------------- scatter (deterministic sum)


def _scatter_op_args(values, index, num_rows):
    from physicsnemo_ops.torch.scatter import index_plan

    plan = index_plan(index, num_rows)
    return values, index, plan.perm, plan.offsets


def _scatter_cases(device):
    g = _gen(14)
    index = torch.randint(0, _SEGMENTS - 3, (190,), generator=g)  # 3 rows get nothing
    out = []
    for dtype in (*_ALL_FLOATS, torch.int32, torch.int64):
        if dtype.is_floating_point:
            values = torch.randn(190, 3, generator=g).to(dtype)
        else:
            values = torch.randint(-50, 50, (190, 3), generator=g).to(dtype)
        out.append(Case(f"{dtype}".removeprefix("torch."), (values, index, _SEGMENTS)))
    out.append(
        Case("3d-int32-index", (torch.randn(190, 2, 2, generator=g), index.int(), _SEGMENTS))
    )
    out.append(Case("empty", (torch.empty(0, 2), index[:0], 4)))
    return _to(device, out)


def _scatter_reference(values, index, num_rows):
    from support import oracles

    return torch.from_numpy(oracles.segment_sum(values.double(), index, num_rows))


def _scatter_check(out, ref, case):
    assert out.dtype == case.args[0].dtype and out.shape == ref.shape
    tol = {torch.float16: 2e-3, torch.bfloat16: 2e-2, torch.float32: 1e-5}.get(out.dtype, 1e-10)
    torch.testing.assert_close(out.cpu().double(), ref, rtol=tol, atol=tol)


def _scatter_grad_case(device):
    g = _gen(15)
    index = torch.randint(0, 6, (30,), generator=g).to(device)
    values = torch.randn(30, 2, generator=g, dtype=torch.float64).to(device)
    return (values, index, 6), (0,)


def _scatter_ordered(values, index, num_rows):
    """The public sum in deterministic mode, which is what this table serves."""
    import physicsnemo_ops
    from physicsnemo_ops.torch import scatter

    before = physicsnemo_ops.are_deterministic_algorithms_enabled()
    physicsnemo_ops.use_deterministic_algorithms(True)
    try:
        return scatter(values, index, num_rows)
    finally:
        physicsnemo_ops.use_deterministic_algorithms(before)


SCATTER_SUM_ORDERED = OpSpec(
    call=_scatter_ordered,
    name="scatter_sum_ordered",
    module="scatter",
    public="scatter",
    custom_op="_scatter_ordered_op",
    impls="scatter_ordered_impls",
    prep=_scatter_op_args,
    cases=_scatter_cases,
    reference=_scatter_reference,
    check=_scatter_check,
    grad_case=_scatter_grad_case,
    op_args=_scatter_op_args,
)

# -------------------------------------------------------------------- sdf


def _sdf_op_args(vertices, faces, points, max_dist=float("inf"), sign="pseudo_normal"):
    from physicsnemo_ops.ops.sdf import DEFAULT_ACCURACY, DEFAULT_THRESHOLD, sign_mode_code
    from physicsnemo_ops.torch.sdf import sdf_build

    st = sdf_build(vertices, faces)
    pts = points.reshape(-1, 3).contiguous()
    code = sign_mode_code(sign)
    scalars = (float(max_dist), code, DEFAULT_ACCURACY, DEFAULT_THRESHOLD)
    return (pts, st.vertices, st.faces, st.flags, list(st.data), *scalars)


def _sdf_prep(vertices, faces, points, max_dist=float("inf"), sign="pseudo_normal"):
    from physicsnemo_ops.ops.sdf import DEFAULT_ACCURACY, DEFAULT_THRESHOLD, sign_mode_code
    from physicsnemo_ops.torch.sdf import SdfStructure, sdf_build_impls

    if not sdf_build_impls.candidates(vertices, faces):
        pts = points.reshape(-1, 3).contiguous()
        flags = torch.zeros(1, dtype=torch.int32, device=vertices.device)
        return (
            pts,
            SdfStructure(vertices, faces, flags, ()),
            float(max_dist),
            sign_mode_code(sign),
            DEFAULT_ACCURACY,
            DEFAULT_THRESHOLD,
        )
    pts, v, f, flags, data, *scalars = _sdf_op_args(vertices, faces, points, max_dist, sign)
    return (pts, SdfStructure(v, f, flags, tuple(data)), *scalars)


def _sdf_cases(device):
    from support import sdf_meshes as meshes

    rng = np.random.default_rng(16)
    out = []
    for name, (v, f) in {
        "tetra": meshes.tetrahedron(),
        "car": meshes.make_car_mesh(2),
        "car-open": meshes.make_car_mesh(2, "open"),
    }.items():
        v = torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32))
        f = torch.from_numpy(np.ascontiguousarray(f)).int()
        q = torch.from_numpy((rng.random((300, 3)) * 3 - 1.5).astype(np.float32))
        q[0] = float("nan")  # a miss
        for sign in ("pseudo_normal", "winding_number", "none"):
            if name != "car" and sign == "pseudo_normal":
                continue  # boundary edges (holes; the tetra's faces share no vertices)
            out.append(Case(f"{name}-{sign}", (v, f, q, float("inf"), sign)))
        out.append(Case(f"{name}-max-dist", (v, f, q.reshape(30, 10, 3), 0.3, "none")))
    return _to(device, out)


def _sdf_reference(vertices, faces, points, max_dist=float("inf"), sign="pseudo_normal"):
    from support import sdf_meshes as meshes

    ref_sign = "none" if sign == "none" else "winding_number"
    v, f, p = (x.cpu().numpy() for x in (vertices, faces, points))
    sdf, closest, face, _ = meshes.sdf_reference(v, f, p, max_dist, ref_sign)
    diag = float(np.linalg.norm(v.max(0) - v.min(0)))
    return sdf.reshape(points.shape[:-1]), closest, face, diag


def _sdf_check(out, ref, case):
    sdf, closest, face = (t.cpu().numpy() for t in out)
    ref_sdf, ref_closest, ref_face, diag = ref
    assert sdf.shape == ref_sdf.shape and closest.shape == (*ref_sdf.shape, 3)
    sdf, closest, face, ref_sdf = sdf.ravel(), closest.reshape(-1, 3), face.ravel(), ref_sdf.ravel()
    miss = np.isnan(ref_sdf)
    np.testing.assert_array_equal(np.isnan(sdf), miss)
    np.testing.assert_array_equal(face[miss], -1)
    hit = ~miss
    atol = 1e-5 * diag
    np.testing.assert_allclose(np.abs(sdf[hit]), np.abs(ref_sdf[hit]), atol=atol, rtol=0)
    away = hit & (np.abs(ref_sdf) > 0.05 * diag)  # the sign is decided away from the surface
    np.testing.assert_array_equal(np.sign(sdf[away]), np.sign(ref_sdf[away]))
    same = hit & (face == ref_face)  # equidistant faces may differ in fp32
    assert same.sum() > 0.9 * hit.sum()
    np.testing.assert_allclose(closest[same], ref_closest[same], atol=10 * atol, rtol=0)


def _sdf_vmap_cases(device):
    from support import sdf_meshes as meshes

    v, f = meshes.make_car_mesh(1)
    v = torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)).to(device)
    f = torch.from_numpy(np.ascontiguousarray(f)).int().to(device)
    q = torch.rand(3, 50, 3, generator=_gen(17)).to(device) * 3 - 1.5
    return [((None, None, 0), (v, f, q))]


def _sdf_opcheck_cases(device):
    # No misses: opcheck compares outputs exactly, and NaN != NaN.
    return [
        Case(c.id, (*c.args[:2], c.args[2][1:], *c.args[3:]))
        for c in _sdf_cases(device)
        if "max-dist" not in c.id
    ]


def _sdf_public(vertices, faces, points, max_dist=float("inf"), sign="pseudo_normal"):
    from physicsnemo_ops.torch import signed_distance_field

    return signed_distance_field(vertices, faces, points, max_dist=max_dist, sign=sign)


SDF = OpSpec(
    call=_sdf_public,
    name="sdf",
    module="sdf",
    public="signed_distance_field",
    custom_op="_sdf_query_op",
    impls="sdf_query_impls",
    prep=_sdf_prep,
    cases=_sdf_cases,
    reference=_sdf_reference,
    check=_sdf_check,
    vmap_cases=_sdf_vmap_cases,
    opcheck_cases=_sdf_opcheck_cases,
    op_args=_sdf_op_args,
)

# -------------------------------------------------------------- attention

# Relative max error vs float64 math: fp32 runs TF32-class by default.
_ATTN_TOL = {torch.float64: 1e-7, torch.float32: 3e-3, torch.float16: 2e-2, torch.bfloat16: 4e-2}


def _attn_check(out, ref, case):
    outs = out if isinstance(out, tuple) else (out,)
    refs = ref if isinstance(ref, tuple) else (ref,)
    for o, r in zip(outs, refs, strict=True):
        assert o.shape == r.shape
        tol = _ATTN_TOL[case.args[0].dtype]
        err = (o.double() - r).abs().max() / r.abs().max().clamp_min(1e-30)
        assert err.item() < tol, (case.id, err.item())


def _bhnd_spec(name: str) -> OpSpec:
    def prep(q, k, v):
        return q, k, v, q.shape[-1] ** -0.5, "tf32"

    def cases(device):
        g = _gen(31)
        out = []
        for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
            for n_q, n_kv, d in ((37, 133, 32), (5, 300, 40)):
                q, k, v = (torch.randn(2, 3, n, d, generator=g) for n in (n_q, n_kv, n_kv))
                args = tuple(t.to(dtype) for t in (q, k, v))
                out.append(Case(f"{str(dtype)[6:]}-{n_q}x{n_kv}x{d}", args))
        return _to(device, out)

    def reference(q, k, v):
        q, k, v = (t.double() for t in (q, k, v))
        p = torch.softmax(q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5, dim=-1)
        return p @ v

    def grad_case(device):
        g = _gen(32)
        q, k, v = (torch.randn(1, 2, n, 8, generator=g, dtype=torch.float64) for n in (5, 7, 7))
        return (q.to(device), k.to(device), v.to(device)), (0, 1, 2)

    def vmap_cases(device):
        g = _gen(33)
        q, k, v = (torch.randn(3, 2, 2, n, 16, generator=g) for n in (9, 20, 20))
        return [((0, 0, 0), (q.to(device), k.to(device), v.to(device)))]

    return OpSpec(
        name=name,
        module="attention",
        public=name,
        custom_op=f"_{name}_op",
        impls=f"{name}_impls",
        prep=prep,
        cases=cases,
        reference=reference,
        check=_attn_check,
        grad_case=grad_case,
        vmap_cases=vmap_cases,
        op_args=prep,
        vmap_check=lambda a, b, _: torch.testing.assert_close(a, b, rtol=3e-3, atol=3e-3),
    )


ATTN_SDPA = _bhnd_spec("attn_sdpa")
ATTN_LSE_REDUCE = _bhnd_spec("attn_lse_reduce")


def _apply_prep(kq, keys, values):
    return kq, keys, values, kq.shape[-1] ** -0.5, "tf32"


def _apply_cases(device):
    g = _gen(34)
    out = []
    for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
        for n, s, d in ((300, 16, 32), (77, 40, 40)):
            kq = torch.randn(2, n, 3, d, generator=g)
            keys, values = (torch.randn(2, 3, s, d, generator=g) for _ in range(2))
            out.append(
                Case(
                    f"{str(dtype)[6:]}-{n}x{s}x{d}",
                    (kq.to(dtype), keys.to(dtype), values.to(dtype)),
                )
            )
    return _to(device, out)


def _apply_reference(kq, keys, values):
    kq, keys, values = (t.double() for t in (kq, keys, values))
    logits = torch.einsum("bnhd,bhsd->bnhs", kq, keys) * kq.shape[-1] ** -0.5
    return torch.einsum("bnhs,bhsd->bnhd", torch.softmax(logits, dim=-1), values)


def _apply_grad_case(device):
    g = _gen(35)
    kq = torch.randn(1, 6, 2, 8, generator=g, dtype=torch.float64)
    keys, values = (torch.randn(1, 2, 4, 8, generator=g, dtype=torch.float64) for _ in range(2))
    return (kq.to(device), keys.to(device), values.to(device)), (0, 1, 2)


def _apply_vmap_cases(device):
    g = _gen(36)
    kq = torch.randn(3, 2, 30, 2, 16, generator=g)
    keys, values = (torch.randn(3, 2, 2, 8, 16, generator=g) for _ in range(2))
    return [((0, 0, 0), (kq.to(device), keys.to(device), values.to(device)))]


ATTN_APPLY = OpSpec(
    name="attn_apply",
    module="attention",
    public="attn_apply",
    custom_op="_attn_apply_op",
    impls="attn_apply_impls",
    prep=_apply_prep,
    cases=_apply_cases,
    reference=_apply_reference,
    check=_attn_check,
    grad_case=_apply_grad_case,
    vmap_cases=_apply_vmap_cases,
    op_args=_apply_prep,
    vmap_check=lambda a, b, _: torch.testing.assert_close(a, b, rtol=3e-3, atol=3e-3),
)


def _slice_prep(logits, fx, bias=None):
    return logits, fx, bias, None, "tf32"


def _slice_cases(device):
    g = _gen(37)
    out = []
    for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
        for n, h, s, d in ((777, 4, 16, 16), (101, 3, 20, 24)):
            logits = torch.randn(2, n, h, s, generator=g)
            fx = torch.randn(2, n, h, d, generator=g)
            bias = torch.randn(h, s, generator=g)
            tag = f"{str(dtype)[6:]}-{n}x{h}x{s}x{d}"
            out.append(Case(tag, (logits.to(dtype), fx.to(dtype))))
            out.append(Case(f"{tag}-bias", (logits.to(dtype), fx.to(dtype), bias.to(dtype))))
    return _to(device, out)


def _slice_reference(logits, fx, bias=None):
    z = logits.double() + (0 if bias is None else bias.double())
    w = torch.softmax(z, dim=-1)
    return torch.einsum("bnhs,bnhd->bhsd", w, fx.double()), w.sum(1)


def _slice_grad_case(device):
    g = _gen(38)
    logits = torch.randn(1, 9, 2, 4, generator=g, dtype=torch.float64)
    fx = torch.randn(1, 9, 2, 3, generator=g, dtype=torch.float64)
    bias = torch.randn(2, 4, generator=g, dtype=torch.float64)
    return (logits.to(device), fx.to(device), bias.to(device)), (0, 1, 2)


SLICE_SOFTMAX_REDUCE = OpSpec(
    name="slice_attn_softmax_reduce",
    module="attention.slice_attention",
    public="slice_attn_softmax_reduce",
    custom_op="_softmax_reduce_op",
    impls="slice_reduce_impls",
    prep=_slice_prep,
    cases=_slice_cases,
    reference=_slice_reference,
    check=_attn_check,
    grad_case=_slice_grad_case,
    op_args=_slice_prep,
)


# ---------------------------------------------------- slice_attn_flash_encode


def _flash_prep(x_mid, fx_mid, w_slice, bias, inv_tau):
    acc = torch.promote_types(x_mid.dtype, torch.float32)
    return x_mid, fx_mid, w_slice, bias, inv_tau.to(acc), True


def _flash_cases(device):
    g = _gen(52)
    out = []
    # A common model shape and an odd one.
    for dtype in (torch.float32, torch.float64, torch.bfloat16):
        for n, h, s, d in ((300, 2, 256, 32), (77, 3, 20, 12)):
            x, fx = (torch.randn(2, n, h, d, generator=g) for _ in range(2))
            w = torch.randn(s, d, generator=g) * d**-0.5
            bias = torch.randn(s, generator=g) * 0.1
            inv_tau = torch.linspace(0.5, 2.0, h)
            args = (x.to(dtype), fx.to(dtype), w.to(dtype), bias.to(dtype), inv_tau)
            out.append(Case(f"{str(dtype)[6:]}-{n}x{h}x{s}x{d}", args))
    return _to(device, out)


def _flash_reference(x_mid, fx_mid, w_slice, bias, inv_tau):
    z = torch.einsum("bnhd,sd->bnhs", x_mid.double(), w_slice.double()) + bias.double()
    p = torch.softmax(z * inv_tau.double()[:, None], dim=-1)
    return torch.einsum("bnhs,bnhd->bhsd", p, fx_mid.double()), p.sum(1)


def _flash_grad_case(device):
    g = _gen(53)
    x, fx = (torch.randn(1, 7, 2, 3, generator=g, dtype=torch.float64) for _ in range(2))
    w = torch.randn(5, 3, generator=g, dtype=torch.float64)
    bias = torch.randn(5, generator=g, dtype=torch.float64)
    inv_tau = torch.tensor([0.7, 1.6], dtype=torch.float64)
    return tuple(t.to(device) for t in (x, fx, w, bias, inv_tau)), (0, 1, 2, 3, 4)


SLICE_FLASH_ENCODE = OpSpec(
    name="slice_attn_flash_encode",
    module="attention.slice_flash_encode",
    public="slice_attn_flash_encode",
    custom_op="_flash_encode_op",
    impls="flash_encode_impls",
    prep=_flash_prep,
    cases=_flash_cases,
    reference=_flash_reference,
    check=_attn_check,
    grad_case=_flash_grad_case,
    op_args=_flash_prep,
)

# ------------------------------------------------------------- layer_norm


def _ln_prep(x, weight=None, bias=None, residual=None, rms=False):
    c = x.shape[-1]
    r = residual.reshape(-1, c) if residual is not None else None
    return (x.reshape(-1, c), weight, bias, r, 1e-5, rms)


def _ln_public(x, weight=None, bias=None, residual=None, rms=False):
    from physicsnemo_ops.torch.layer_norm import layer_norm, rms_norm

    if rms:
        return rms_norm(x, weight, residual=residual, return_residual=residual is not None)
    return layer_norm(x, weight, bias, residual=residual, return_residual=residual is not None)


def _ln_cases(device):
    g = _gen(51)
    out = []
    for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
        tag = str(dtype)[6:]
        x = (torch.randn(5, 67, 72, generator=g) * 3 + 1).to(dtype)
        w = torch.randn(72, generator=g).to(dtype)
        b = torch.randn(72, generator=g).to(dtype)
        r = torch.randn(5, 67, 72, generator=g).to(dtype)
        out += [
            Case(f"{tag}-layer", (x, w, b)),
            Case(f"{tag}-layer-res", (x, w, b, r)),
            Case(f"{tag}-layer-bare", (x,)),
            Case(f"{tag}-rms", (x, w, None, None, True)),
            Case(f"{tag}-rms-res", (x, w, None, r, True)),
        ]
    out.append(Case("wide", (torch.randn(9, 1500, generator=g), torch.randn(1500, generator=g))))
    out.append(Case("empty-rows", (torch.randn(0, 8, generator=g),)))
    return _to(device, out)


def _ln_reference(x, weight=None, bias=None, residual=None, rms=False):
    h = x.double() + (residual.double() if residual is not None else 0)
    c = x.shape[-1]
    w = weight.double() if weight is not None else None
    if rms:
        out = torch.nn.functional.rms_norm(h, (c,), w, eps=1e-5)
    else:
        b = bias.double() if bias is not None else None
        out = torch.nn.functional.layer_norm(h, (c,), w, b, eps=1e-5)
    # h rounds to x's dtype first, as in plain torch math
    h_rounded = (x + residual) if residual is not None else None
    return out, h_rounded


def _ln_check(out, ref, case):
    want, h_want = ref
    x = case.args[0]
    tol = {torch.float64: 1e-10, torch.float32: 1e-5, torch.float16: 4e-3, torch.bfloat16: 3e-2}[
        x.dtype
    ]
    got = out[0] if isinstance(out, tuple) else out
    assert got.dtype == x.dtype and got.shape == x.shape
    if h_want is not None:  # recompute the reference from the rounded h
        torch.testing.assert_close(out[1], h_want, rtol=0, atol=0)
        rms = bool(case.args[4]) if len(case.args) > 4 else False
        want, _ = _ln_reference(h_want, *case.args[1:3], None, rms)
    torch.testing.assert_close(got.double(), want, rtol=tol, atol=tol)


def _ln_grad_case(device):
    g = _gen(52)
    x = torch.randn(6, 10, generator=g, dtype=torch.float64)
    w = torch.randn(10, generator=g, dtype=torch.float64)
    b = torch.randn(10, generator=g, dtype=torch.float64)
    r = torch.randn(6, 10, generator=g, dtype=torch.float64)
    return tuple(t.to(device) for t in (x, w, b, r)), (0, 1, 2, 3)


def _ln_vmap_cases(device):
    g = _gen(53)
    x = torch.randn(3, 7, 16, generator=g).to(device)
    w = torch.randn(16, generator=g).to(device)
    return [((0, None), (x, w))]


LAYER_NORM = OpSpec(
    name="layer_norm",
    module="layer_norm",
    public="layer_norm",
    custom_op="_layer_norm_op",
    impls="layer_norm_impls",
    prep=_ln_prep,
    cases=_ln_cases,
    reference=_ln_reference,
    check=_ln_check,
    grad_case=_ln_grad_case,
    vmap_cases=_ln_vmap_cases,
    op_args=_ln_prep,
    call=_ln_public,
)


# --------------------------------------------------------------- epilogue


def _epilogue_prep(y, bias=None, residual=None, act=0, scale=1.0, out_dtype=None):
    return (y, bias, residual, act, 0.01, scale, out_dtype or y.dtype)


def _epilogue_public(y, bias=None, residual=None, act=0, scale=1.0, out_dtype=None):
    from physicsnemo_ops.torch.epilogue import epilogue

    return epilogue(
        y, bias=bias, residual=residual, activation=act, scale=scale, out_dtype=out_dtype
    )


def _epilogue_cases(device):
    g = _gen(41)
    out = []
    for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
        y = torch.randn(3, 37, 24, generator=g).to(dtype)
        b = torch.randn(24, generator=g).to(dtype)
        out.extend(Case(f"{str(dtype)[6:]}-act{act}", (y, b, None, act, 0.5)) for act in range(8))
        r32 = torch.randn(3, 37, 24, generator=g)
        out.append(Case(f"{str(dtype)[6:]}-res-f32", (y, b, r32, 3, 1.5, torch.float32)))
        out.append(Case(f"{str(dtype)[6:]}-bare", (y,)))
    out.append(Case("empty", (torch.randn(0, 5, generator=g), torch.randn(5, generator=g))))
    return _to(device, out)


def _epilogue_reference(y, bias=None, residual=None, act=0, scale=1.0, out_dtype=None):
    from physicsnemo_ops.torch.fused_mlp import _act

    z = y.double() * scale + (0 if bias is None else bias.double())
    z = _act(z, act, 0.01)
    return z + (0 if residual is None else residual.double()), out_dtype or y.dtype


def _epilogue_check(out, ref, case):
    want, dtype = ref
    assert out.dtype == dtype and out.shape == want.shape
    tol = {torch.float64: 1e-12, torch.float32: 1e-5, torch.float16: 1e-3, torch.bfloat16: 8e-3}
    torch.testing.assert_close(out.double(), want, rtol=tol[dtype], atol=tol[dtype])


def _epilogue_grad_case(device):
    g = _gen(42)
    y = torch.randn(4, 6, generator=g, dtype=torch.float64)
    b = torch.randn(6, generator=g, dtype=torch.float64)
    r = torch.randn(4, 6, generator=g, dtype=torch.float64)
    return (y.to(device), b.to(device), r.to(device), 5, 0.7), (0, 1, 2)


def _epilogue_vmap_cases(device):
    g = _gen(43)
    y = torch.randn(3, 5, 8, generator=g).to(device)
    b = torch.randn(8, generator=g).to(device)
    bb = torch.randn(3, 8, generator=g).to(device)
    return [((0, None), (y, b)), ((0, 0), (y, bb))]


EPILOGUE = OpSpec(
    name="epilogue",
    module="epilogue",
    public="epilogue",
    custom_op="_epilogue_op",
    impls="epilogue_impls",
    prep=_epilogue_prep,
    cases=_epilogue_cases,
    reference=_epilogue_reference,
    check=_epilogue_check,
    grad_case=_epilogue_grad_case,
    vmap_cases=_epilogue_vmap_cases,
    op_args=_epilogue_prep,
    call=_epilogue_public,
)

SPECS = [
    SEGMENT_SUM,
    KNN,
    FARTHEST_POINT_SAMPLING,
    RADIUS_SEARCH,
    RADIUS_SEARCH_CSR,
    SEGMENT_MIN,
    SEGMENT_MAX,
    *CSR_SPECS,
    UNIQUE_ROWS,
    LOOKUP_ROWS,
    SCATTER_SUM_ORDERED,
    SDF,
    ATTN_SDPA,
    ATTN_LSE_REDUCE,
    ATTN_APPLY,
    SLICE_SOFTMAX_REDUCE,
    SLICE_FLASH_ENCODE,
    LAYER_NORM,
    EPILOGUE,
]
