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

"""unique_rows / lookup_rows: bit-exact torch.unique(dim=0)/np.unique parity
in sorted mode, multiset parity + invariants in unsorted mode, cross-call
determinism, dense-duplicate shapes, lookup misses and canonicalization,
rejection of unsupported bounds and widths, CPU/CUDA parity."""

from __future__ import annotations

import numpy as np
import pytest

CASES = [
    # (n, c, index_bound) — spans all-dup, all-distinct, and dense duplicates
    (100_000, 2, 5_000),
    (50_000, 2, 40),  # dense duplicates
    (10_000, 1, 2**31),  # single column, huge bound
    (777, 8, 7),  # widest rows
    (64, 3, 1),  # index_bound 1: every row is [0, 0, 0]
    (0, 2, 10),  # empty
]


def np_reference(rows):
    """np.unique(axis=0) with inverse and counts (always sorted)."""
    return np.unique(rows, axis=0, return_inverse=True, return_counts=True)


def make_rows(n, c, bound, dtype=np.int64, seed=3):
    return np.random.default_rng(seed).integers(0, bound, (n, c)).astype(dtype)


@pytest.mark.gpu
@pytest.mark.torch
class TestUniqueTorch:
    @pytest.mark.parametrize(("n", "c", "bound"), CASES)
    @pytest.mark.parametrize("dtype", [np.int32, np.int64])
    def test_sorted_torch_unique_parity(self, n, c, bound, dtype):
        import torch
        from physicsnemo_ops.torch import unique_rows

        if dtype == np.int32 and bound > 2**31 - 1:
            pytest.skip("bound exceeds int32")
        rows_np = make_rows(n, c, bound, dtype)
        rows = torch.from_numpy(rows_np).cuda()
        u, inv, cnt = unique_rows(rows, bound, return_inverse=True, return_counts=True, trim=True)
        ru, ri, rc = torch.unique(rows, dim=0, return_inverse=True, return_counts=True)
        assert torch.equal(u, ru)
        assert inv.dtype == cnt.dtype == torch.int32
        assert torch.equal(inv.long(), ri)
        assert torch.equal(cnt.long(), rc)

    @pytest.mark.parametrize(("n", "c", "bound"), CASES)
    def test_unsorted_multiset_parity_and_invariants(self, n, c, bound):
        import torch
        from physicsnemo_ops.torch import unique_rows

        rows_np = make_rows(n, c, bound)
        rows = torch.from_numpy(rows_np).cuda()
        u, inv, cnt, nu = unique_rows(
            rows, bound, sorted=False, return_inverse=True, return_counts=True
        )
        k = int(nu.item())
        ru = torch.unique(rows, dim=0) if n else rows
        assert k == ru.shape[0]
        if n:
            assert torch.equal(torch.unique(u[:k], dim=0), ru)  # same set
            assert torch.equal(u[inv], rows)  # inverse invariant
            assert int(cnt[:k].sum()) == n
        assert (u[k:] == 0).all()
        assert (cnt[k:] == 0).all()

    def test_untrimmed_count_device_and_dtype(self):
        import torch
        from physicsnemo_ops.torch import unique_rows

        rows = torch.randint(0, 100, (1000, 2), device="cuda")
        _, nu = unique_rows(rows, 100)
        assert nu.device.type == "cuda"
        assert nu.dtype == torch.int32 and nu.shape == ()
        # trim=True returns the lone, exact-size unique tensor.
        trimmed = unique_rows(rows, 100, trim=True)
        assert trimmed.shape == (int(nu), 2)

    def test_cross_call_determinism_sorted(self):
        import torch
        from physicsnemo_ops.torch import unique_rows

        rows = torch.from_numpy(make_rows(500_000, 2, 1_000)).cuda()
        a = unique_rows(rows, 1_000, return_inverse=True, return_counts=True)
        b = unique_rows(rows, 1_000, return_inverse=True, return_counts=True)
        assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))

    def test_cpu_matches_cuda_sorted(self):
        import torch
        from physicsnemo_ops.torch import unique_rows

        rows_np = make_rows(20_000, 3, 30)
        gpu = unique_rows(
            torch.from_numpy(rows_np).cuda(), 30, return_inverse=True, return_counts=True
        )
        cpu = unique_rows(torch.from_numpy(rows_np), 30, return_inverse=True, return_counts=True)
        for g, c in zip(gpu, cpu, strict=True):
            assert torch.equal(g.cpu(), c)

    def test_compile_untrimmed(self):
        import torch
        from physicsnemo_ops.torch import unique_rows

        rows = torch.from_numpy(make_rows(10_000, 2, 100)).cuda()
        fn = torch.compile(lambda r: unique_rows(r, 100)[0], fullgraph=True)
        ru = torch.unique(rows, dim=0)
        assert torch.equal(fn(rows)[: ru.shape[0]], ru)

    def test_bound_and_dtype_errors(self):
        import torch
        from physicsnemo_ops.torch import unique_rows

        rows = torch.zeros(4, 2, dtype=torch.int64, device="cuda")
        with pytest.raises(ValueError, match="2\\*\\*63"):
            unique_rows(rows, 2**40)
        with pytest.raises(ValueError, match="C must be"):
            unique_rows(torch.zeros(4, 9, dtype=torch.int64, device="cuda"), 10)
        with pytest.raises(TypeError, match="int32/int64"):
            unique_rows(rows.float(), 10)
        with pytest.raises(ValueError, match="index_bound"):
            unique_rows(rows, 0)

    def test_side_stream(self):
        import torch
        from physicsnemo_ops.torch import unique_rows

        rows = torch.from_numpy(make_rows(200_000, 2, 500)).cuda()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            u = unique_rows(rows * 1, 500, trim=True)
        stream.synchronize()
        assert torch.equal(u, torch.unique(rows, dim=0))


@pytest.mark.gpu
@pytest.mark.torch
class TestLookupTorch:
    def _ref_and_queries(self, bound=3_000, seed=5):
        import torch

        ref = torch.unique(torch.from_numpy(make_rows(30_000, 2, bound, seed=seed)).cuda(), dim=0)
        return ref, bound

    def test_hits_and_misses(self):
        import torch
        from physicsnemo_ops.torch import lookup_rows

        ref, bound = self._ref_and_queries()
        present = ref[::3]
        idx = lookup_rows(ref, present, bound)
        assert (idx >= 0).all()
        assert torch.equal(ref[idx.long()], present)
        # values out of range are misses, not errors
        oob = torch.full((10, 2), bound + 7, dtype=ref.dtype, device="cuda")
        assert (lookup_rows(ref, oob, bound) == -1).all()

    def test_true_misses(self):
        import torch
        from physicsnemo_ops.torch import lookup_rows

        # reference on even keys only; odd-key queries can never match
        ref = torch.arange(0, 1000, 2, dtype=torch.int64, device="cuda").reshape(-1, 1)
        odd = torch.arange(1, 1000, 2, dtype=torch.int64, device="cuda").reshape(-1, 1)
        assert (lookup_rows(ref, odd, 1000) == -1).all()

    def test_canonicalize_matches_reversed_pairs(self):
        import torch
        from physicsnemo_ops.torch import lookup_rows

        ref, bound = self._ref_and_queries()
        reversed_rows = ref[::5].flip(1)
        idx = lookup_rows(ref, reversed_rows, bound, canonicalize=True)
        found = idx >= 0
        srt = torch.sort(ref, dim=1).values
        assert torch.equal(srt[idx[found].long()], torch.sort(reversed_rows[found], dim=1).values)

    def test_duplicate_reference_rows_pick_a_valid_one(self):
        import torch
        from physicsnemo_ops.torch import lookup_rows

        ref = torch.tensor([[3, 4]] * 50 + [[1, 2]], dtype=torch.int64, device="cuda")
        idx = lookup_rows(ref, torch.tensor([[3, 4]], dtype=torch.int64, device="cuda"), 10)
        assert 0 <= idx.item() < 50  # any duplicate is a correct answer

    def test_cpu_matches_cuda(self):
        import torch
        from physicsnemo_ops.torch import lookup_rows

        ref, bound = self._ref_and_queries()
        qry = torch.from_numpy(make_rows(5_000, 2, bound + 50, seed=9)).cuda()
        gpu = lookup_rows(ref, qry, bound)
        cpu = lookup_rows(ref.cpu(), qry.cpu(), bound)
        assert torch.equal(gpu.cpu(), cpu)

    def test_empty_reference(self):
        import torch
        from physicsnemo_ops.torch import lookup_rows

        ref = torch.empty(0, 2, dtype=torch.int64, device="cuda")
        qry = torch.zeros(5, 2, dtype=torch.int64, device="cuda")
        assert (lookup_rows(ref, qry, 10) == -1).all()


class TestCpuOnly:
    """CPU paths need no GPU; un-marked so GPU-less runs include them."""

    @pytest.mark.torch
    @pytest.mark.parametrize(("n", "c", "bound"), CASES)
    def test_unique_cpu_np_parity(self, n, c, bound):
        import torch
        from physicsnemo_ops.torch import unique_rows

        rows_np = make_rows(n, c, bound)
        u, inv, cnt = unique_rows(
            torch.from_numpy(rows_np), bound, return_inverse=True, return_counts=True, trim=True
        )
        if n == 0:
            assert u.shape[0] == 0
            return
        ru, ri, rc = np_reference(rows_np)
        np.testing.assert_array_equal(u.numpy(), ru)
        np.testing.assert_array_equal(inv.numpy(), ri.reshape(-1))
        np.testing.assert_array_equal(cnt.numpy(), rc)

    @pytest.mark.torch
    def test_lookup_cpu(self):
        import torch
        from physicsnemo_ops.torch import lookup_rows

        ref_np = np.unique(make_rows(5_000, 2, 200), axis=0)
        qry_np = make_rows(1_000, 2, 250, seed=13)
        idx = lookup_rows(torch.from_numpy(ref_np), torch.from_numpy(qry_np), 200)
        ref_set = {tuple(r) for r in ref_np.tolist()}
        for q, i in zip(qry_np.tolist(), idx.tolist(), strict=True):
            if i >= 0:
                assert ref_np[i].tolist() == q
            else:
                assert tuple(q) not in ref_set

    @pytest.mark.torch
    def test_cpu_out_of_range_rows_raise(self):
        import torch
        from physicsnemo_ops.torch import unique_rows

        rows = torch.tensor([[5, 5]], dtype=torch.int64)
        with pytest.raises(ValueError, match="index_bound"):
            unique_rows(rows, 3)

    @pytest.mark.torch
    def test_cpu_argument_errors_come_from_the_definitions(self):
        import torch
        from physicsnemo_ops.torch import lookup_rows, unique_rows

        rows = torch.zeros(4, 2, dtype=torch.int64)
        with pytest.raises(ValueError, match="unique_rows: rows must be 2-D"):
            unique_rows(rows[0], 10)
        with pytest.raises(ValueError, match="unique_rows: C must be"):
            unique_rows(torch.zeros(4, 9, dtype=torch.int64), 10)
        with pytest.raises(TypeError, match="unique_rows: rows must be int32/int64"):
            unique_rows(rows.float(), 10)
        with pytest.raises(ValueError, match="lookup_rows: index_bound"):
            lookup_rows(rows, rows, 0)
        with pytest.raises(ValueError, match="share C"):
            lookup_rows(rows, rows[:, :1], 10)
        with pytest.raises(TypeError, match="share one dtype"):
            lookup_rows(rows, rows.int(), 10)

    @pytest.mark.torch
    def test_traced_output_shapes_follow_the_definitions(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        import torch
        from physicsnemo_ops.ops.unique_rows import LOOKUP_ROWS, UNIQUE_ROWS
        from physicsnemo_ops.torch._spec import dtype_code
        from physicsnemo_ops.torch.unique_rows import _lookup_rows_op, _unique_rows_op

        with FakeTensorMode() as mode:
            rows = mode.from_tensor(torch.zeros(6, 3, dtype=torch.int32))
            outs = _unique_rows_op(rows, 5, True, True, True)
            idx = _lookup_rows_op(rows, rows, 5, False)
        got = tuple((tuple(t.shape), dtype_code(t.dtype)) for t in outs)
        assert got == UNIQUE_ROWS.abstract_eval(
            (6, 3), dtype_code(torch.int32), dtype_code(torch.int32)
        )
        assert (tuple(idx.shape), dtype_code(idx.dtype)) == LOOKUP_ROWS.abstract_eval((6, 3))
