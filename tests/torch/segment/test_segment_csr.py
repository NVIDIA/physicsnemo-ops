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

"""CSR segment reductions: numpy parity on both devices, torch_scatter drop-in
semantics (empty segments are 0 in EVERY mode), autograd, run-to-run bitwise
determinism, dispatcher integration, and gather_csr."""

from __future__ import annotations

import functools

import numpy as np
import pytest

from support.oracles import segment_reduce_csr as reference

OPS = ("sum", "mean", "var", "min", "max")


def make_case(dtype, num_elements=2000, num_segments=64, features=(3,), seed=7):
    """Random values + a CSR pointer containing empty and single-row segments."""
    rng = np.random.default_rng(seed)
    if np.issubdtype(np.dtype(dtype), np.integer):
        values = rng.integers(-1000, 1000, size=(num_elements, *features)).astype(dtype)
    else:
        values = rng.standard_normal((num_elements, *features)).astype(dtype)
    cuts = np.sort(rng.integers(0, num_elements + 1, num_segments - 1))
    offsets = np.concatenate([[0], cuts, [num_elements]]).astype(np.int64)
    return values, offsets


def apply(frontend, op, values, offsets, ddof=0):
    """Call one frontend's segment_<op>_csr."""
    fn = functools.partial(frontend.segment_csr, reduce=op)
    return fn(values, offsets, ddof=ddof) if op == "var" and ddof else fn(values, offsets)


TOL = {"rtol": 2e-4, "atol": 2e-4}


def segment_ids(offsets):
    """Sorted per-row segment index for a CSR pointer (the ``batch`` vector)."""
    return np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))


@pytest.mark.gpu
@pytest.mark.torch
class TestSemantics:
    def test_empty_segments_zero_every_mode(self):
        """torch_scatter parity: empty segments are 0 even for min/max/mean."""
        import torch
        from physicsnemo_ops import torch as pno_torch

        values = torch.randn(10, 2, device="cuda", dtype=torch.float64) + 100.0
        offsets = torch.tensor([0, 0, 5, 5, 10, 10], device="cuda")
        for op in OPS:
            out = apply(pno_torch, op, values, offsets)
            assert (out[[0, 2, 4]] == 0).all(), op

    def test_var_ddof_short_segments_zero(self):
        import torch
        from physicsnemo_ops import torch as pno_torch

        values = torch.randn(3, device="cuda", dtype=torch.float64)
        offsets = torch.tensor([0, 1, 3], device="cuda")  # lengths 1, 2
        out = pno_torch.segment_csr(values.unsqueeze(1), offsets, ddof=1, reduce="var")
        assert out[0, 0] == 0  # n - ddof == 0
        assert out[1, 0] != 0

    def test_extremum_indices(self):
        import torch
        from physicsnemo_ops import torch as pno_torch

        values, offsets = make_case(np.float64, num_elements=500, num_segments=20)
        v = torch.from_numpy(values).cuda()
        o = torch.from_numpy(offsets).cuda()
        out, arg = pno_torch.segment_csr(v, o, return_indices=True, reduce="min")
        arg_np, out_np = arg.cpu().numpy(), out.cpu().numpy()
        for s in range(len(offsets) - 1):
            b, e = offsets[s], offsets[s + 1]
            for c in range(values.shape[1]):
                if b == e:
                    assert arg_np[s, c] == -1
                else:
                    assert b <= arg_np[s, c] < e
                    assert values[arg_np[s, c], c] == out_np[s, c]

    def test_extremum_tie_break_lowest_index(self):
        import torch
        from physicsnemo_ops import torch as pno_torch

        values = torch.zeros(64, 1, device="cuda", dtype=torch.float32)  # all tied
        offsets = torch.tensor([0, 64], device="cuda")
        for reduce in ("min", "max"):
            _, arg = pno_torch.segment_csr(values, offsets, reduce=reduce, return_indices=True)
            assert arg.item() == 0

    def test_int_sum_exact(self):
        import torch
        from physicsnemo_ops import torch as pno_torch

        # Beyond f64's 2^53 integer range: the integer sum must be exact.
        values = torch.full((4, 1), 2**60, device="cuda", dtype=torch.int64)
        offsets = torch.tensor([0, 4], device="cuda")
        out = pno_torch.segment_csr(values, offsets)
        assert out.item() == 4 * 2**60

    def test_16bit_sum_is_accurate(self):
        import torch
        from physicsnemo_ops import torch as pno_torch

        values = torch.full((4096, 1), 0.001, device="cuda", dtype=torch.float16)
        offsets = torch.tensor([0, 4096], device="cuda")
        out = pno_torch.segment_csr(values, offsets)
        assert abs(out.item() - 4096 * 0.001) < 0.05

    def test_1d_values(self):
        import torch
        from physicsnemo_ops import torch as pno_torch

        values, offsets = make_case(np.float64, features=())
        out = pno_torch.segment_csr(
            torch.from_numpy(values).cuda(), torch.from_numpy(offsets).cuda(), reduce="mean"
        )
        np.testing.assert_allclose(out.cpu().numpy(), reference("mean", values, offsets), **TOL)

    def test_errors(self):
        import torch
        from physicsnemo_ops import torch as pno_torch

        values = torch.randint(0, 5, (4, 1), device="cuda", dtype=torch.int32)
        offsets = torch.tensor([0, 4], device="cuda")
        with pytest.raises(TypeError, match="cast"):
            pno_torch.segment_csr(values, offsets, reduce="mean")
        with pytest.raises(ValueError, match="ddof"):
            pno_torch.segment_csr(values.float(), offsets, ddof=2, reduce="var")
        with pytest.raises(TypeError, match="offsets"):
            pno_torch.segment_csr(values, offsets.float())
        with pytest.raises(ValueError, match="device"):
            pno_torch.segment_csr(values, offsets.cpu())


@pytest.mark.gpu
@pytest.mark.torch
class TestDeterminism:
    def test_repeat_run_bit_equal(self):
        import torch
        from physicsnemo_ops import torch as pno_torch

        values, offsets = make_case(np.float32, num_elements=200_000, num_segments=37)
        v = torch.from_numpy(values).cuda()
        o = torch.from_numpy(offsets).cuda()
        for op in ("sum", "mean", "var"):
            a = apply(pno_torch, op, v, o)
            b = apply(pno_torch, op, v, o)
            assert torch.equal(a, b), op
            np.testing.assert_allclose(a.cpu().numpy(), reference(op, values, offsets), **TOL)

    def test_extremum_repeat_run_bit_equal(self):
        import torch
        from physicsnemo_ops import torch as pno_torch

        values, offsets = make_case(np.float32)
        v, o = torch.from_numpy(values).cuda(), torch.from_numpy(offsets).cuda()
        out, arg = pno_torch.segment_csr(v, o, return_indices=True, reduce="min")
        out2, arg2 = pno_torch.segment_csr(v, o, return_indices=True, reduce="min")
        assert torch.equal(out, out2) and torch.equal(arg, arg2)
        np.testing.assert_allclose(out.cpu().numpy(), reference("min", values, offsets), **TOL)


@pytest.mark.gpu
@pytest.mark.torch
class TestAutograd:
    def _small(self):
        import torch

        values, offsets = make_case(np.float64, num_elements=40, num_segments=9, features=(2,))
        v = torch.from_numpy(values).cuda().requires_grad_(True)
        return v, torch.from_numpy(offsets).cuda()

    @pytest.mark.parametrize("op", OPS)
    def test_gradcheck(self, op):
        import torch
        from physicsnemo_ops import torch as pno_torch

        v, o = self._small()
        torch.autograd.gradcheck(lambda t: apply(pno_torch, op, t, o), (v,))

    def test_var_double_backward(self):
        import torch
        from physicsnemo_ops import torch as pno_torch

        v, o = self._small()
        torch.autograd.gradgradcheck(
            lambda t: pno_torch.segment_csr(t, o, reduce="var").sum(), (v,)
        )

    def test_extremum_grad_masked_for_empty(self):
        import torch
        from physicsnemo_ops import torch as pno_torch

        values = torch.randn(6, 1, device="cuda", dtype=torch.float64, requires_grad=True)
        offsets = torch.tensor([0, 0, 6], device="cuda")  # first segment empty
        pno_torch.segment_csr(values, offsets, reduce="max").sum().backward()
        assert values.grad is not None
        assert values.grad.sum().item() == 1.0  # exactly one argmax receives gradient

    def test_cpu_autograd(self):
        import torch
        from physicsnemo_ops import torch as pno_torch

        values, offsets = make_case(np.float64, num_elements=40, num_segments=9)
        v = torch.from_numpy(values).requires_grad_(True)
        o = torch.from_numpy(offsets)
        torch.autograd.gradcheck(lambda t: pno_torch.segment_csr(t, o, reduce="mean"), (v,))


@pytest.mark.gpu
@pytest.mark.torch
class TestDispatch:
    def test_opcheck(self):
        import torch
        from physicsnemo_ops.torch.segment_csr import (
            _segment_csr_extremum_op,
            _segment_csr_op,
        )

        values, offsets = make_case(np.float32, num_elements=100, num_segments=8)
        v, o = torch.from_numpy(values).cuda(), torch.from_numpy(offsets).cuda()
        torch.library.opcheck(_segment_csr_op, (v, o, 2, 0))
        torch.library.opcheck(_segment_csr_op, (v, o, 4, 1))
        torch.library.opcheck(_segment_csr_extremum_op, (v, o, 0))

    def test_compile(self):
        import torch
        from physicsnemo_ops import torch as pno_torch

        values, offsets = make_case(np.float32)
        v, o = torch.from_numpy(values).cuda(), torch.from_numpy(offsets).cuda()
        fn = torch.compile(lambda t: pno_torch.segment_csr(t, o, reduce="mean") * 2, fullgraph=True)
        torch.testing.assert_close(fn(v), pno_torch.segment_csr(v, o, reduce="mean") * 2)

    def test_vmap(self):
        import torch
        from physicsnemo_ops import torch as pno_torch

        values, offsets = make_case(np.float64, num_elements=300, num_segments=11)
        o = torch.from_numpy(offsets).cuda()
        batch = torch.from_numpy(np.stack([values, values * 2, values - 1])).cuda()
        out = torch.vmap(lambda t: pno_torch.segment_csr(t, o))(batch)
        for i in range(3):
            np.testing.assert_allclose(
                out[i].cpu().numpy(), reference("sum", batch[i].cpu().numpy(), offsets), **TOL
            )

    def test_side_stream(self):
        import torch
        from physicsnemo_ops import torch as pno_torch

        values, offsets = make_case(np.float32, num_elements=100_000)
        v, o = torch.from_numpy(values).cuda(), torch.from_numpy(offsets).cuda()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            out = pno_torch.segment_csr(v * 1, o)
        stream.synchronize()
        np.testing.assert_allclose(out.cpu().numpy(), reference("sum", values, offsets), **TOL)


class TestCpuOnly:
    """CPU paths need no GPU; un-marked so GPU-less runs include them."""

    @pytest.mark.torch
    @pytest.mark.parametrize("op", OPS)
    def test_torch_cpu_parity(self, op):
        import torch
        from physicsnemo_ops import torch as pno_torch

        values, offsets = make_case(np.float64)
        out = apply(pno_torch, op, torch.from_numpy(values), torch.from_numpy(offsets))
        np.testing.assert_allclose(
            out.numpy(), reference(op, values, offsets), rtol=1e-10, atol=1e-10
        )

    @pytest.mark.torch
    def test_cpu_16bit_sum(self):
        import torch
        from physicsnemo_ops import torch as pno_torch

        values = torch.tensor([[1.0], [2.0], [3.0], [4.0]], dtype=torch.float16)
        out = pno_torch.segment_csr(values, torch.tensor([0, 1, 4]))
        assert out.dtype == torch.float16
        assert out.flatten().tolist() == [1.0, 9.0]

    @pytest.mark.torch
    def test_cpu_errors_come_from_the_definition(self):
        import torch
        from physicsnemo_ops import torch as pno_torch
        from physicsnemo_ops.ops.segment_csr import SEGMENT_CSR
        from physicsnemo_ops.torch._spec import spec

        values = torch.randint(0, 5, (4, 1), dtype=torch.int32)
        offsets = torch.tensor([0, 4])
        with pytest.raises(TypeError, match="cast"):
            pno_torch.segment_csr(values, offsets, reduce="mean")
        with pytest.raises(TypeError, match="unsupported dtype"):
            pno_torch.segment_csr(values.half(), offsets, reduce="min")
        with pytest.raises(TypeError, match="offsets"):
            pno_torch.segment_csr(values, offsets.float())
        with pytest.raises(ValueError, match="1-D"):
            pno_torch.segment_csr(values, offsets.reshape(1, 2))
        with pytest.raises(ValueError, match="ddof") as raised:
            pno_torch.segment_csr(values.float(), offsets, ddof=2, reduce="var")
        with pytest.raises(ValueError) as expected:
            SEGMENT_CSR.validate(spec(values.float()), spec(offsets), "var", 2)
        assert str(raised.value) == str(expected.value)


@pytest.mark.torch
class TestBroadcast:
    """segment_broadcast_csr: the transpose of segment_sum_csr (index_select by a
    sorted segment index), with segment_csr(reduce="sum") as its deterministic backward."""

    @pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
    @pytest.mark.parametrize("dtype", ["float32", "bfloat16", "int64"])
    def test_matches_index_select(self, device, dtype):
        import torch
        from physicsnemo_ops import torch as pno_torch

        _, offsets = make_case(np.float32, num_elements=500, num_segments=17)  # has empty segments
        values = torch.randn(17, 3, 2).mul(100).to(getattr(torch, dtype), copy=True).to(device)
        o = torch.from_numpy(offsets).to(device)
        ids = torch.from_numpy(segment_ids(offsets)).to(device)
        out = pno_torch.gather_csr(values, o, num_rows=500)
        assert torch.equal(out, values.index_select(0, ids))
        assert torch.equal(pno_torch.gather_csr(values, o), out)  # num_rows from offsets

    @pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
    def test_gradcheck_and_double_backward(self, device):
        import torch
        from physicsnemo_ops import torch as pno_torch

        _, offsets = make_case(np.float64, num_elements=40, num_segments=9)
        o = torch.from_numpy(offsets).to(device)
        v = torch.randn(9, 2, dtype=torch.float64, device=device, requires_grad=True)
        fn = lambda t: pno_torch.gather_csr(t, o, num_rows=40)
        torch.autograd.gradcheck(fn, (v,))
        torch.autograd.gradgradcheck(fn, (v,))

    @pytest.mark.parametrize("reduce", ["sum", "mean"])
    def test_sum_and_mean_backward_is_broadcast(self, reduce):
        """segment_sum/mean_csr's backward is segment_broadcast_csr, so the
        double backward is the segment sum again."""
        import torch
        from physicsnemo_ops import torch as pno_torch

        _, offsets = make_case(np.float64, num_elements=40, num_segments=9)
        o = torch.from_numpy(offsets)
        x = torch.randn(40, 2, dtype=torch.float64, requires_grad=True)
        op = functools.partial(pno_torch.segment_csr, reduce=reduce)
        go = torch.randn(9, 2, dtype=torch.float64, requires_grad=True)
        (g,) = torch.autograd.grad(op(x, o), x, go, create_graph=True)
        node, seen = g.grad_fn, []
        while node is not None and len(seen) < 4:
            seen.append(type(node).__name__)
            node = node.next_functions[0][0] if node.next_functions else None
        assert any("gather_csr" in name for name in seen), seen
        torch.autograd.gradgradcheck(lambda t: op(t, o), (x,))

    def test_cpu_bf16_backward(self):
        import torch
        from physicsnemo_ops import torch as pno_torch

        offsets = torch.tensor([0, 3, 3, 8])
        v = torch.randn(3, 4, dtype=torch.bfloat16, requires_grad=True)
        upstream = torch.randn(8, 4, dtype=torch.bfloat16)
        pno_torch.gather_csr(v, offsets, num_rows=8).backward(upstream)
        expected = torch.stack(
            [upstream[0:3].float().sum(0), torch.zeros(4), upstream[3:8].float().sum(0)]
        )
        assert v.grad.dtype == torch.bfloat16
        torch.testing.assert_close(v.grad.float(), expected, rtol=1e-2, atol=1e-2)

    @pytest.mark.gpu
    def test_deterministic_and_accurate_bf16_backward(self):
        """One segment of 100k rows in bf16 under deterministic algorithms: the backward
        is bitwise repeatable and within 1e-2 of the float64 reference."""
        import torch
        from physicsnemo_ops import torch as pno_torch

        torch.manual_seed(0)
        n, d = 100_000, 32
        offsets = torch.tensor([0, n], device="cuda")
        upstream = torch.randn(n, d, device="cuda", dtype=torch.bfloat16)
        reference_grad = upstream.double().sum(0, keepdim=True)
        previous = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            grads = []
            for _ in range(2):
                v = torch.randn(1, d, device="cuda", dtype=torch.bfloat16).requires_grad_(True)
                pno_torch.gather_csr(v, offsets, num_rows=n).backward(upstream)
                grads.append(v.grad)
        finally:
            torch.use_deterministic_algorithms(previous)
        assert torch.equal(grads[0], grads[1])
        error = (grads[0].double() - reference_grad).norm() / reference_grad.norm()
        assert error < 1e-2

    @pytest.mark.gpu
    def test_opcheck_compile_vmap(self):
        import torch
        from physicsnemo_ops import torch as pno_torch
        from physicsnemo_ops.torch.segment_csr import _gather_csr_op

        _, offsets = make_case(np.float32, num_elements=300, num_segments=11)
        o = torch.from_numpy(offsets).cuda()
        v = torch.randn(11, 4, device="cuda")
        torch.library.opcheck(_gather_csr_op, (v, o, 300))
        fn = torch.compile(lambda t: pno_torch.gather_csr(t, o, num_rows=300) * 2, fullgraph=True)
        torch.testing.assert_close(fn(v), pno_torch.gather_csr(v, o, num_rows=300) * 2)
        batch = torch.stack([v, v * 2, v - 1])
        out = torch.vmap(lambda t: pno_torch.gather_csr(t, o, num_rows=300))(batch)
        for i in range(3):
            assert torch.equal(out[i], pno_torch.gather_csr(batch[i], o, num_rows=300))

    def test_bad_arguments(self):
        import torch
        from physicsnemo_ops import torch as pno_torch

        v = torch.zeros(2, 3)
        with pytest.raises(TypeError, match="offsets"):
            pno_torch.gather_csr(v, torch.tensor([0.0, 1.0, 2.0]))
        with pytest.raises(ValueError, match="length"):
            pno_torch.gather_csr(v, torch.tensor([0, 2]))
        with pytest.raises(ValueError, match="num_rows"):
            pno_torch.gather_csr(v, torch.tensor([0, 1, 2]), num_rows=-1)
