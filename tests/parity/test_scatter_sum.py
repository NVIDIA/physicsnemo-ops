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

"""Framework parity for the ``scatter`` sum: one test body, every frontend, against
the numpy reference."""

from __future__ import annotations

import numpy as np
import pytest

from support.common import TOLERANCES
from support.oracles import segment_sum as segment_sum_reference

pytestmark = pytest.mark.gpu


class Adapter:
    """to_device / run / to_numpy triple per framework frontend."""

    name: str = ""

    def to_device(self, a: np.ndarray):
        raise NotImplementedError

    def run(self, data, segment_ids, num_segments):
        raise NotImplementedError

    def to_numpy(self, a) -> np.ndarray:
        raise NotImplementedError


class CupyAdapter(Adapter):
    name = "cupy"

    def to_device(self, a):
        import cupy

        return cupy.asarray(a)

    def run(self, data, segment_ids, num_segments):
        from physicsnemo_ops.cuda import scatter

        return scatter(data, segment_ids, num_segments)

    def to_numpy(self, a):
        import cupy

        return cupy.asnumpy(a)


class TorchAdapter(Adapter):
    name = "torch"

    def to_device(self, a):
        import torch

        return torch.from_numpy(a).cuda()

    def run(self, data, segment_ids, num_segments):
        from physicsnemo_ops.torch import scatter

        return scatter(data, segment_ids, num_segments)

    def to_numpy(self, a):
        return a.cpu().numpy()


class JaxAdapter(Adapter):
    name = "jax"

    def to_device(self, a):
        import jax.numpy as jnp

        import jax

        # Without x64, jnp.asarray silently downcasts f64/i64 and breaks parity.
        jax.config.update("jax_enable_x64", True)
        return jnp.asarray(a)

    def run(self, data, segment_ids, num_segments):
        from physicsnemo_ops.jax import scatter

        return scatter(data, segment_ids, num_segments)

    def to_numpy(self, a):
        return np.asarray(a)


ADAPTERS = [
    pytest.param(CupyAdapter(), id="cupy", marks=pytest.mark.cupy),
    pytest.param(TorchAdapter(), id="torch", marks=pytest.mark.torch),
    pytest.param(JaxAdapter(), id="jax", marks=pytest.mark.jax),
]

SHAPES = [
    pytest.param((0,), 4, id="empty-data"),
    pytest.param((17,), 5, id="1d"),
    pytest.param((1000,), 1, id="one-segment"),
    pytest.param((256, 8), 32, id="2d"),
    pytest.param((64, 3, 5), 16, id="3d-folds-features"),
    pytest.param((100, 4), 200, id="empty-segments"),
]


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize("shape,num_segments", SHAPES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.float16, np.int32, np.int64])
@pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
def test_segment_sum_matches_reference(adapter, shape, num_segments, dtype, index_dtype):

    rng = np.random.default_rng(seed=hash((shape, num_segments)) % 2**32)
    if np.issubdtype(dtype, np.integer):
        data = rng.integers(-100, 100, size=shape).astype(dtype)
    else:
        data = rng.standard_normal(shape).astype(dtype)
    ids = rng.integers(0, num_segments, size=shape[:1], dtype=index_dtype)  # unsorted

    expected = segment_sum_reference(data, ids, num_segments)
    result = adapter.to_numpy(
        adapter.run(adapter.to_device(data), adapter.to_device(ids), num_segments)
    )

    assert result.shape == expected.shape
    assert result.dtype == expected.dtype
    if np.issubdtype(dtype, np.integer):
        # Integer sums are exact.
        np.testing.assert_array_equal(result, expected)
    else:
        np.testing.assert_allclose(result, expected, **TOLERANCES[np.dtype(dtype)])


@pytest.mark.torch
def test_counting_pattern_matches_bincount():
    """Counting idiom: summing integer ones per segment equals bincount."""
    import torch
    from physicsnemo_ops.torch import scatter

    ids = torch.randint(0, 33, (10_000,), device="cuda")
    counts = scatter(torch.ones_like(ids), ids, 33)
    torch.testing.assert_close(counts, torch.bincount(ids, minlength=33))


@pytest.mark.cupy
def test_validation_errors():
    import cupy

    from physicsnemo_ops.cuda import scatter

    data = cupy.ones((10, 4), dtype=cupy.float32)
    ids = cupy.zeros(10, dtype=cupy.int64)

    with pytest.raises(ValueError, match="num_rows"):
        scatter(data, ids, 0)
    with pytest.raises(ValueError, match="length"):
        scatter(data, cupy.zeros(5, dtype=cupy.int64), 4)
    with pytest.raises(TypeError, match="int32/int64"):
        scatter(data, ids.astype(cupy.float32), 4)
    with pytest.raises(ValueError, match="contiguous"):
        scatter(cupy.ones((10, 8), dtype=cupy.float32)[:, ::2], ids, 4)
