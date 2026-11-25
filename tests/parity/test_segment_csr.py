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

"""CSR segment reductions: numpy parity across frontends, and torch CPU vs
CUDA parity."""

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


@pytest.mark.gpu
@pytest.mark.parametrize("op", OPS)
class TestParity:
    @pytest.mark.torch
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_torch_cuda(self, op, dtype):
        import torch
        from physicsnemo_ops import torch as pno_torch

        values, offsets = make_case(dtype)
        out = apply(
            pno_torch, op, torch.from_numpy(values).cuda(), torch.from_numpy(offsets).cuda()
        )
        np.testing.assert_allclose(out.cpu().numpy(), reference(op, values, offsets), **TOL)

    @pytest.mark.jax
    def test_jax(self, op):
        import jax.numpy as jnp

        from physicsnemo_ops import jax as pno_jax

        values, offsets = make_case(np.float32)
        out = apply(pno_jax, op, jnp.asarray(values), jnp.asarray(offsets))
        np.testing.assert_allclose(np.asarray(out), reference(op, values, offsets), **TOL)

    @pytest.mark.cupy
    def test_cupy(self, op):
        import cupy

        from physicsnemo_ops import cuda as pno_cuda

        values, offsets = make_case(np.float32)
        out = apply(pno_cuda, op, cupy.asarray(values), cupy.asarray(offsets))
        np.testing.assert_allclose(cupy.asnumpy(out), reference(op, values, offsets), **TOL)

    @pytest.mark.torch
    def test_torch_cpu_matches_cuda(self, op):
        import torch
        from physicsnemo_ops import torch as pno_torch

        values, offsets = make_case(np.float64)
        v, o = torch.from_numpy(values), torch.from_numpy(offsets)
        cpu = apply(pno_torch, op, v, o)
        gpu = apply(pno_torch, op, v.cuda(), o.cuda())
        torch.testing.assert_close(cpu, gpu.cpu())
