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

"""gather_rows / the deterministic ``scatter`` sum: index_select and scatter-sum parity (repeats, empty
rows, CPU and CUDA), mutual-transpose autograd to second order, bitwise repeatable
and accurate bf16 reductions under deterministic algorithms, plan validation, and
dispatcher integration (opcheck, fullgraph compile)."""

from __future__ import annotations

import pytest

# These tests cover the fixed-order paths.
pytestmark = pytest.mark.usefixtures("deterministic")

torch = pytest.importorskip("torch")

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]


def make_index(num_rows=37, n=500, seed=3, device="cpu"):
    """Random index with repeats; the last rows are never hit (empty)."""
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, num_rows - 3, (n,), generator=g).to(device)


def scatter_reference(values, index, num_rows):
    """f64 index_add reference."""
    out = torch.zeros((num_rows, *values.shape[1:]), dtype=torch.float64, device=values.device)
    return out.index_add_(0, index.long(), values.double())


@pytest.mark.torch
class TestParity:
    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("dtype", ["float32", "bfloat16", "int64"])
    @pytest.mark.parametrize("index_dtype", ["int32", "int64"])
    def test_gather_matches_index_select(self, device, dtype, index_dtype):
        from physicsnemo_ops import torch as pno_torch

        index = make_index(device=device).to(getattr(torch, index_dtype))
        values = torch.randn(37, 2, 3).mul(50).to(getattr(torch, dtype)).to(device)
        out = pno_torch.gather_rows(values, index)
        assert torch.equal(out, values.index_select(0, index))

    @pytest.mark.parametrize("device", DEVICES)
    def test_scatter_matches_reference(self, device):
        from physicsnemo_ops import torch as pno_torch

        index = make_index(device=device)
        values = torch.randn(500, 4, dtype=torch.float64, device=device)
        out = pno_torch.scatter(values, index, 37)
        torch.testing.assert_close(out, scatter_reference(values, index, 37))
        assert torch.equal(out[-3:], torch.zeros_like(out[-3:]))  # empty rows

    @pytest.mark.parametrize("device", DEVICES)
    def test_plan_reuse_matches_fresh_plan(self, device):
        from physicsnemo_ops import torch as pno_torch

        index = make_index(device=device)
        plan = pno_torch.index_plan(index, 37)
        values = torch.randn(500, 4, device=device)
        assert torch.equal(
            pno_torch.scatter(values, index, 37, plan=plan),
            pno_torch.scatter(values, index, 37),
        )
        assert int(plan.offsets[-1]) == 500
        assert torch.equal(index[plan.perm], index.sort(stable=True).values)


@pytest.mark.torch
class TestAutograd:
    @pytest.mark.parametrize("device", DEVICES)
    def test_gradcheck_both_ops(self, device):
        from physicsnemo_ops import torch as pno_torch

        index = make_index(num_rows=9, n=40, device=device)
        plan = pno_torch.index_plan(index, 9)
        src = torch.randn(9, 2, dtype=torch.float64, device=device, requires_grad=True)
        rows = torch.randn(40, 2, dtype=torch.float64, device=device, requires_grad=True)

        def gather(t):
            return pno_torch.gather_rows(t, index, plan)

        def scatter(t):
            return pno_torch.scatter(t, index, 9, plan=plan)

        torch.autograd.gradcheck(gather, (src,))
        torch.autograd.gradgradcheck(gather, (src,))
        torch.autograd.gradcheck(scatter, (rows,))
        torch.autograd.gradgradcheck(scatter, (rows,))

    @pytest.mark.parametrize("device", DEVICES)
    def test_gather_grad_matches_index_select(self, device):
        from physicsnemo_ops import torch as pno_torch

        index = make_index(device=device)
        upstream = torch.randn(500, 3, dtype=torch.float64, device=device)
        a = torch.randn(37, 3, dtype=torch.float64, device=device, requires_grad=True)
        b = a.detach().clone().requires_grad_(True)
        pno_torch.gather_rows(a, index).backward(upstream)
        b.index_select(0, index).backward(upstream)
        torch.testing.assert_close(a.grad, b.grad)

    def test_cpu_bf16_backward(self):
        from physicsnemo_ops import torch as pno_torch

        index = make_index()
        values = torch.randn(37, 4, dtype=torch.bfloat16, requires_grad=True)
        upstream = torch.randn(500, 4, dtype=torch.bfloat16)
        pno_torch.gather_rows(values, index).backward(upstream)
        assert values.grad.dtype == torch.bfloat16
        torch.testing.assert_close(
            values.grad.double(), scatter_reference(upstream, index, 37), rtol=1e-2, atol=5e-2
        )


@pytest.mark.gpu
@pytest.mark.torch
class TestDeterminism:
    def test_repeatable_and_accurate_in_bf16(self):
        """High fan-in (5,000 rows into each of 20 targets) in bf16 under deterministic
        algorithms: bitwise repeatable and within 1e-2 of the float64 reference."""
        from physicsnemo_ops import torch as pno_torch

        torch.manual_seed(0)
        index = torch.randint(0, 20, (100_000,), device="cuda")
        plan = pno_torch.index_plan(index, 20)
        upstream = torch.randn(100_000, 16, device="cuda", dtype=torch.bfloat16)
        reference = scatter_reference(upstream, index, 20)
        previous = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            grads = []
            for _ in range(2):
                v = torch.randn(20, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                pno_torch.gather_rows(v, index, plan).backward(upstream)
                grads.append(v.grad)
            sums = [pno_torch.scatter(upstream, index, 20, plan=plan) for _ in range(2)]
        finally:
            torch.use_deterministic_algorithms(previous)
        assert torch.equal(grads[0], grads[1]) and torch.equal(sums[0], sums[1])
        for t in (grads[0], sums[0]):
            assert (t.double() - reference).norm() / reference.norm() < 1e-2


@pytest.mark.torch
class TestApi:
    def test_bad_arguments(self):
        from physicsnemo_ops import torch as pno_torch

        index = make_index()
        values = torch.randn(37, 2)
        with pytest.raises(TypeError, match="int32/int64"):
            pno_torch.index_plan(index.float(), 37)
        with pytest.raises(ValueError, match="1-D"):
            pno_torch.index_plan(index.reshape(10, 50), 37)
        with pytest.raises(ValueError, match="number of rows"):
            pno_torch.gather_rows(values, index, pno_torch.index_plan(index, 40))
        with pytest.raises(ValueError, match="different length"):
            pno_torch.gather_rows(values, index[:10], pno_torch.index_plan(index, 37))
        with pytest.raises(ValueError, match="same length"):
            pno_torch.scatter(torch.randn(499, 2), index, 37)
        with pytest.raises(ValueError, match="num_rows"):
            pno_torch.index_plan(index, -1)
        with pytest.raises(ValueError, match="different num_rows"):
            pno_torch.scatter(values[index], index, 37, plan=pno_torch.index_plan(index, 40))
        with pytest.raises(TypeError, match="int32/int64"):
            pno_torch.gather_rows(values, index.float(), pno_torch.index_plan(index, 37))

    def test_definitions(self):
        from physicsnemo_ops import torch as pno_torch
        from physicsnemo_ops.ops import OPS
        from physicsnemo_ops.ops.scatter import GATHER_ROWS, INDEX_PLAN, SCATTER
        from physicsnemo_ops.torch._spec import dtype_code

        for opdef in (INDEX_PLAN, GATHER_ROWS, SCATTER):
            assert OPS[opdef.name] is opdef and hasattr(pno_torch, opdef.name)
        index = make_index()
        values = torch.randn(37, 2, 3, dtype=torch.float64)
        plan = pno_torch.index_plan(index, 37)
        (perm_shape, _), (offsets_shape, _) = INDEX_PLAN.abstract_eval(tuple(index.shape), 37)
        assert (tuple(plan.perm.shape), tuple(plan.offsets.shape)) == (perm_shape, offsets_shape)
        rows = pno_torch.gather_rows(values, index, plan)
        shape, dtype = GATHER_ROWS.abstract_eval(tuple(values.shape), dtype_code(values.dtype), 500)
        assert (tuple(rows.shape), dtype_code(rows.dtype)) == (shape, dtype)
        sums = pno_torch.scatter(rows, index, 37, plan=plan)
        shape, dtype = SCATTER.abstract_eval(tuple(rows.shape), dtype_code(rows.dtype), 37)
        assert (tuple(sums.shape), dtype_code(sums.dtype)) == (shape, dtype)

    @pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
    def test_out_of_range_index_sync_debug(self, device, monkeypatch):
        """Negative / too-large indices raise under PHYSICSNEMO_OPS_SYNC_DEBUG=1 only."""
        from physicsnemo_ops import torch as pno_torch

        values = torch.randn(3, 2, device=device)
        negative = torch.tensor([0, -1, 2], device=device)
        too_large = torch.tensor([0, 7, 2], device=device)
        monkeypatch.setenv("PHYSICSNEMO_OPS_SYNC_DEBUG", "1")
        with pytest.raises(ValueError, match=r"\[0, 3\)"):
            pno_torch.gather_rows(values, negative)
        with pytest.raises(ValueError, match=r"\[0, 3\)"):
            pno_torch.gather_rows(values, too_large)
        with pytest.raises(ValueError, match=r"\[0, 3\)"):
            pno_torch.scatter(values, too_large, 3)
        with pytest.raises(ValueError, match=r"\[0, 3\)"):
            pno_torch.scatter(values, negative, 3)
        ok = torch.tensor([2, 0, 2], device=device)
        assert torch.equal(pno_torch.gather_rows(values, ok), values[ok])
        assert torch.equal(pno_torch.gather_rows(values, ok[:0]), values[:0])
        monkeypatch.setenv("PHYSICSNEMO_OPS_SYNC_DEBUG", "0")
        pno_torch.scatter(values, too_large, 3)  # precondition, unchecked

    @pytest.mark.gpu
    def test_opcheck_and_compile(self):
        from physicsnemo_ops import torch as pno_torch
        from physicsnemo_ops.torch.scatter import _gather_rows_op, _scatter_ordered_op

        index = make_index(device="cuda")
        plan = pno_torch.index_plan(index, 37)
        src = torch.randn(37, 8, device="cuda")
        rows = torch.randn(500, 8, device="cuda")
        torch.library.opcheck(_gather_rows_op, (src, index, plan.perm, plan.offsets))
        torch.library.opcheck(_scatter_ordered_op, (rows, index, plan.perm, plan.offsets))

        def fn(s, r):
            return (
                pno_torch.gather_rows(s, index, plan) * 2
                + pno_torch.scatter(r, index, 37, plan=plan).sum()
            )

        compiled = torch.compile(fn, fullgraph=True)
        torch.testing.assert_close(compiled(src, rows), fn(src, rows))

    @pytest.mark.parametrize("device", DEVICES)
    def test_permuted_feature_layout(self, device):
        """values[index] keeps a transposed feature layout; the op returns the
        contiguous layout its fake rule declares, so opcheck and fullgraph
        compile hold."""
        from physicsnemo_ops import torch as pno_torch
        from physicsnemo_ops.torch.scatter import _gather_rows_op

        torch._dynamo.reset()
        index = make_index(num_rows=8, n=20, device=device)
        plan = pno_torch.index_plan(index, 8)
        src = torch.randn(8, 3, 4, device=device).transpose(1, 2)
        out = pno_torch.gather_rows(src, index, plan)
        assert out.is_contiguous() and torch.equal(out, src[index])
        torch.library.opcheck(_gather_rows_op, (src, index, plan.perm, plan.offsets))
        compiled = torch.compile(lambda s: pno_torch.gather_rows(s, index, plan), fullgraph=True)
        torch.testing.assert_close(compiled(src), src[index])
