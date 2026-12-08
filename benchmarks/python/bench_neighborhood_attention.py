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

"""2D neighborhood attention benchmarks: attn_na2d vs NATTEN's na2d.

The default shape is the StormScope DiT attention (1 x 128 x 160 tokens, 16
heads x 48, window 31). ``pno`` is the default route at precision
``"tf32"``; ``pno-tf32x3`` is the fp32-class split-TF32 variant (fp32
only). The NATTEN peer runs when ``natten`` is installed (fp32 there is
NATTEN's exact kernel). Without the backend the native size tier shrinks the
grid, since the native implementation is torch math.
"""

from __future__ import annotations

import _data as data
import pytest

_DTYPES = ["float32", "bfloat16"] if data.FULL else ["float32"]
# (B, H, W, heads, D, window)
_SHAPE = (1, 32, 40, 4, 48, 15) if data.NATIVE_SIZES else (1, 128, 160, 16, 48, 31)
_IMPLS = ["pno", "pno-tf32x3", "natten"]


def _tensors(dtype_name: str):
    import torch

    gen = torch.Generator(device="cuda").manual_seed(0)
    b, h, w, heads, d, _ = _SHAPE
    dtype = getattr(torch, dtype_name)
    return tuple(
        torch.randn(b, h, w, heads, d, device="cuda", dtype=dtype, generator=gen) for _ in range(3)
    )


def _impl(impl: str, dtype_name: str):
    window = _SHAPE[-1]
    if impl == "natten":
        natten = pytest.importorskip("natten")
        return lambda q, k, v: natten.functional.na2d(q, k, v, kernel_size=window)
    if impl == "pno-tf32x3" and dtype_name != "float32":
        pytest.skip("split-TF32 is an fp32 precision")
    from physicsnemo_ops.torch import attn_na2d

    precision = "tf32x3" if impl == "pno-tf32x3" else "tf32"
    return lambda q, k, v: attn_na2d(q, k, v, window, precision=precision)


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("impl", _IMPLS)
def bench_forward(gpu_bench, impl, dtype):
    q, k, v = _tensors(dtype)
    fn = _impl(impl, dtype)
    gpu_bench(lambda: fn(q, k, v), group="neighborhood_attention/na2d/fwd")


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("impl", _IMPLS)
def bench_forward_backward(gpu_bench, impl, dtype):
    import torch

    q, k, v = _tensors(dtype)
    fn = _impl(impl, dtype)

    def run():
        ts = [t.detach().requires_grad_(True) for t in (q, k, v)]
        out = fn(*ts)
        out.backward(torch.ones_like(out))

    gpu_bench(run, group="neighborhood_attention/na2d/fwd_bwd")
