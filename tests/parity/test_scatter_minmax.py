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

"""segment_min / segment_max: parity vs numpy across frontends and dtypes."""

from __future__ import annotations

import functools

import numpy as np
import pytest

from support.oracles import segment_reduce as reference

pytestmark = pytest.mark.gpu

N, C, SEGMENTS = 200, 3, 16  # SEGMENTS chosen so some segments are empty


def make_case(dtype, seed=5):
    rng = np.random.default_rng(seed)
    if np.issubdtype(np.dtype(dtype), np.integer):
        data = rng.integers(-1000, 1000, size=(N, C)).astype(dtype)
    else:
        data = (rng.standard_normal((N, C)) * 100).astype(dtype)
    # ids drawn from [0, SEGMENTS-4): the last few segments stay empty
    ids = rng.integers(0, SEGMENTS - 4, N).astype(np.int64)
    return data, ids


@pytest.mark.parametrize("kind", ["min", "max"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
class TestParity:
    @pytest.mark.cupy
    def test_cupy(self, kind, dtype):
        import cupy

        from physicsnemo_ops import cuda as pno_cuda

        data, ids = make_case(dtype)
        fn = functools.partial(pno_cuda.scatter, reduce=kind)
        out = cupy.asnumpy(fn(cupy.asarray(data), cupy.asarray(ids), SEGMENTS))
        np.testing.assert_array_equal(out, reference(kind, data, ids, SEGMENTS))

    @pytest.mark.torch
    def test_torch(self, kind, dtype):
        import torch
        from physicsnemo_ops import torch as pno_torch

        data, ids = make_case(dtype)
        fn = functools.partial(pno_torch.scatter, reduce=kind)
        out = fn(torch.from_numpy(data).cuda(), torch.from_numpy(ids).cuda(), SEGMENTS)
        np.testing.assert_array_equal(out.cpu().numpy(), reference(kind, data, ids, SEGMENTS))

    @pytest.mark.jax
    def test_jax(self, kind, dtype):
        import jax.numpy as jnp

        import jax
        from physicsnemo_ops import jax as pno_jax

        jax.config.update("jax_enable_x64", True)
        data, ids = make_case(dtype)
        fn = functools.partial(pno_jax.scatter, reduce=kind)
        out = fn(jnp.asarray(data), jnp.asarray(ids), SEGMENTS)
        np.testing.assert_array_equal(np.asarray(out), reference(kind, data, ids, SEGMENTS))
