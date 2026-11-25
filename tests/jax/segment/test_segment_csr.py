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

"""CSR segment reductions on the JAX frontend: jit and grad vs finite
differences, extremum gradients, reverse-over-reverse, and the native
fallback vs the numpy oracle."""

from __future__ import annotations

import numpy as np
import pytest

from support.oracles import segment_reduce_csr as reference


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


TOL = {"rtol": 2e-4, "atol": 2e-4}


@pytest.mark.gpu
@pytest.mark.jax
class TestJaxTransforms:
    def test_jit_grad_finite_diff(self):
        import jax.numpy as jnp

        import jax
        from physicsnemo_ops import jax as pno_jax

        values, offsets = make_case(np.float32, num_elements=200, num_segments=9)
        v, o = jnp.asarray(values), jnp.asarray(offsets)
        fn = jax.jit(lambda x: pno_jax.segment_csr(x, o, reduce="var").sum())
        grad = jax.grad(fn)(v)
        eps, idx = 1e-2, (5, 1)
        fd = (fn(v.at[idx].add(eps)) - fn(v.at[idx].add(-eps))) / (2 * eps)
        np.testing.assert_allclose(float(grad[idx]), float(fd), rtol=5e-2, atol=1e-3)

    def test_extremum_grad(self):
        import jax.numpy as jnp

        import jax
        from physicsnemo_ops import jax as pno_jax

        values, offsets = make_case(np.float32, num_elements=200, num_segments=9)
        v, o = jnp.asarray(values), jnp.asarray(offsets)
        grad = jax.grad(lambda x: pno_jax.segment_csr(x, o, reduce="min").sum())(v)
        nonempty = (np.diff(offsets) > 0).sum()
        np.testing.assert_allclose(float(grad.sum()), float(nonempty * values.shape[1]), rtol=1e-6)

    def test_rev_over_rev(self):
        import jax.numpy as jnp

        import jax
        from physicsnemo_ops import jax as pno_jax

        values, offsets = make_case(np.float32, num_elements=60, num_segments=5)
        v, o = jnp.asarray(values), jnp.asarray(offsets)
        inner = lambda x: pno_jax.segment_csr(x, o, reduce="var").sum()
        h = jax.grad(lambda x: jax.grad(inner)(x).sum())(v)
        assert np.isfinite(np.asarray(h)).all()

    def test_native_fallback_parity(self):
        import jax.numpy as jnp

        import importlib

        # The package attribute of this name is the function; fetch the module.
        mod = importlib.import_module("physicsnemo_ops.jax.segment_csr")

        values, offsets = make_case(np.float32)
        v, o = jnp.asarray(values), jnp.asarray(offsets)
        codes = {"min": 0, "max": 1, "sum": 2, "mean": 3, "var": 4}
        for op, code in codes.items():
            if op in ("min", "max"):
                out = mod._native_extremum(v, o, code)[0]
            else:
                out = mod._native(v, o, code, 0)
            np.testing.assert_allclose(np.asarray(out), reference(op, values, offsets), **TOL)


@pytest.mark.jax
@pytest.mark.parametrize("which", ["min", "max"])
def test_extremum_indices_match_torch(which):
    """`return_indices` gives the indices the torch frontend gives, and the values at them."""
    import jax.numpy as jnp

    torch = pytest.importorskip("torch")
    from physicsnemo_ops import jax as pno_jax
    from physicsnemo_ops import torch as pno_torch

    values, offsets = make_case(np.float32, num_elements=500, num_segments=40)
    values[::7] = values[1::7]  # ties: the lowest index wins
    out, arg = pno_jax.segment_csr(
        jnp.asarray(values), jnp.asarray(offsets), reduce=which, return_indices=True
    )
    t_out, t_arg = pno_torch.segment_csr(
        torch.from_numpy(values), torch.from_numpy(offsets), reduce=which, return_indices=True
    )
    assert arg.dtype == jnp.int32
    np.testing.assert_array_equal(np.asarray(out), t_out.numpy())
    np.testing.assert_array_equal(np.asarray(arg), t_arg.numpy())
    assert (np.asarray(arg)[np.diff(offsets) == 0] == -1).all()  # empty segments


@pytest.mark.jax
def test_broadcast_matches_numpy_and_is_the_transpose_of_sum():
    import jax.numpy as jnp

    import jax
    from physicsnemo_ops import jax as pno_jax

    values, offsets = make_case(np.float32, num_elements=300, num_segments=20)
    per_segment = np.random.default_rng(1).standard_normal((20, 3)).astype(np.float32)
    want = np.repeat(per_segment, np.diff(offsets), axis=0)
    o = jnp.asarray(offsets)
    np.testing.assert_array_equal(np.asarray(pno_jax.gather_csr(per_segment, o)), want)
    fn = jax.jit(lambda v: pno_jax.gather_csr(v, o, 300))
    np.testing.assert_array_equal(np.asarray(fn(jnp.asarray(per_segment))), want)
    with pytest.raises(ValueError, match="num_rows"):
        jax.jit(lambda v, p: pno_jax.gather_csr(v, p))(jnp.asarray(per_segment), o)
    # Its gradient is the CSR sum of the cotangent.
    weights = jnp.asarray(values)
    grad = jax.grad(lambda v: (pno_jax.gather_csr(v, o, 300) * weights).sum())(
        jnp.asarray(per_segment)
    )
    np.testing.assert_allclose(
        np.asarray(grad),
        np.add.reduceat(values, offsets[:-1].clip(max=299), axis=0)
        * (np.diff(offsets) > 0)[:, None],
        rtol=1e-5,
        atol=1e-5,
    )
