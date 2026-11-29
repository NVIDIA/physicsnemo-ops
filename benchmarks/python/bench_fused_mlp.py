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

"""Fused MLP benchmarks: ours vs eager torch vs torch.compile, fwd and fwd+bwd.

Tall-skinny Linear stacks as GNN/sciml models run them (the shapes in
``_SHAPES``), SiLU between layers.
Peers are the unfused ``F.linear`` chain (eager) and the same chain under
``torch.compile`` (warmed inside the fixture's warmup). fwd+bwd also records
peak GPU memory.
"""

from __future__ import annotations

import _data as data
import pytest

_DTYPES = ["bfloat16", "float32", "float16"] if data.FULL else ["bfloat16", "float32"]
_N = 1_000_000 if data.FULL else 200_000
# (label, widths): square hidden stacks plus an MGN-style encoder.
_SHAPES = {
    "c64-l3": (64, 64, 64, 64),
    "c128-l3": (128, 128, 128, 128),
    "c32-l2": (32, 32, 32),
    "c256-l3": (256, 256, 256, 256),
    "mgn-3-128-128-64": (3, 128, 128, 64),
}
_SHAPES_SEL = data._select(_SHAPES, ("c64-l3", "c128-l3", "mgn-3-128-128-64"))
_IMPLS = ["pno", "torch-eager", "torch-compile"]


def _tensors(shape_key: str, dtype_name: str, requires_grad: bool):
    """
    Build x, weights, biases for one shape.

    Parameters
    ----------
    shape_key : str
        Key into ``_SHAPES``.
    dtype_name : str
        Torch dtype attribute name.
    requires_grad : bool
        Mark x/weights/biases as trainable.

    Returns
    -------
    tuple
        ``(x, weights, biases)`` on CUDA.
    """
    import torch

    widths = _SHAPES[shape_key]
    dtype = getattr(torch, dtype_name)
    gen = torch.Generator().manual_seed(3)
    x = torch.randn(_N, widths[0], generator=gen).to(dtype).cuda().requires_grad_(requires_grad)
    ws, bs = [], []
    for i in range(len(widths) - 1):
        w = (torch.randn(widths[i + 1], widths[i], generator=gen) * widths[i] ** -0.5).to(dtype)
        b = (torch.randn(widths[i + 1], generator=gen) * 0.1).to(dtype)
        ws.append(w.cuda().requires_grad_(requires_grad))
        bs.append(b.cuda().requires_grad_(requires_grad))
    return x, ws, bs


def _eager(x, ws, bs):
    """
    Unfused torch forward (the eager peer).

    Parameters
    ----------
    x : torch.Tensor
        Input.
    ws : list of torch.Tensor
        Weights.
    bs : list of torch.Tensor
        Biases.

    Returns
    -------
    torch.Tensor
        Output.
    """
    import torch.nn.functional as F

    h = x
    for i, (w, b) in enumerate(zip(ws, bs, strict=True)):
        h = F.linear(h, w, b)
        if i < len(ws) - 1:
            h = F.silu(h)
    return h


def _impl(impl: str):
    """
    Resolve the forward callable for an ``impl`` axis value.

    Parameters
    ----------
    impl : str
        ``"pno"``, ``"torch-eager"``, or ``"torch-compile"``.

    Returns
    -------
    callable
        ``fn(x, ws, bs)``.
    """
    if impl == "pno":
        from physicsnemo_ops.torch import fused_mlp

        return lambda x, ws, bs: fused_mlp(x, ws, bs, activation="silu")
    if impl == "torch-compile":
        import torch

        # One shared code object across every (shape, dtype, grad) case would
        # exceed dynamo's recompile limit and silently fall back to eager.
        torch._dynamo.reset()
        return torch.compile(_eager, dynamic=False)
    return _eager


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("shape", _SHAPES_SEL)
@pytest.mark.parametrize("impl", _IMPLS)
def bench_forward(gpu_bench, impl, shape, dtype):
    x, ws, bs = _tensors(shape, dtype, requires_grad=False)
    fn = _impl(impl)
    gpu_bench(lambda: fn(x, ws, bs), group=f"fused_mlp/{shape}/fwd")


@pytest.mark.gpu
@pytest.mark.torch
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("shape", _SHAPES_SEL)
@pytest.mark.parametrize("impl", _IMPLS)
def bench_forward_backward(gpu_bench, impl, shape, dtype):
    import torch

    x, ws, bs = _tensors(shape, dtype, requires_grad=True)
    fn = _impl(impl)

    def run():
        out = fn(x, ws, bs)
        out.backward(torch.ones_like(out))

    gpu_bench(run, group=f"fused_mlp/{shape}/fwd_bwd", peak_mem=True)
