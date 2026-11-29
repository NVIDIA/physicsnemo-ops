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

"""Under torch.compile, every op with a backward custom op keeps it:
AOTAutograd's backward graph holds that op (not the composite backward)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from functorch.compile import aot_function, make_boxed_func

import physicsnemo_ops.torch as P
from physicsnemo_ops import _backend

pytestmark = [pytest.mark.torch, pytest.mark.gpu]


def _backward_targets(fn, *args):
    graphs = {}

    def keep(name):
        def compiler(gm, example_inputs):
            graphs[name] = gm
            return make_boxed_func(gm.forward)

        return compiler

    out = aot_function(fn, fw_compiler=keep("fw"), bw_compiler=keep("bw"))(*args)
    out = out[0] if isinstance(out, (tuple, list)) else out
    out.float().sum().backward()
    return {str(n.target) for n in graphs["bw"].graph.nodes if n.op == "call_function"}


def _inputs():
    d, bf = "cuda", torch.bfloat16

    def r(*shape):
        return torch.randn(*shape, device=d, dtype=bf, requires_grad=True)

    return {
        "slice_attn_softmax_reduce": (
            lambda a, b: P.slice_attn_softmax_reduce(a, b),
            r(1, 512, 4, 32),
            r(1, 512, 4, 32),
        ),
        "attn_lse_reduce": (
            lambda a, b: P.attn_lse_reduce(a, b, b),
            r(1, 4, 32, 32),
            r(1, 4, 512, 32),
        ),
        "attn_sdpa": (lambda a, b: P.attn_sdpa(a, b, b), r(1, 4, 32, 32), r(1, 4, 512, 32)),
        "attn_apply": (lambda a, b: P.attn_apply(a, b, b), r(1, 512, 4, 32), r(1, 4, 32, 32)),
        # aot_function traces only its arguments: w must be one, not a capture.
        "slice_attn_flash_encode": (
            lambda a, b, w: P.slice_attn_flash_encode(
                a, b, w, torch.zeros(256, device=d, dtype=bf), torch.ones(4, device=d)
            ),
            r(1, 512, 4, 32),
            r(1, 512, 4, 32),
            r(256, 32),
        ),
        "layer_norm": (lambda a, w: P.layer_norm(a, w), r(4, 512, 32), r(32)),
        "fused_mlp": (
            lambda a, w1, w2: P.fused_mlp(a, [w1, w2]),
            r(4096, 64),
            r(64, 64),
            r(64, 64),
        ),
        "attn_apply_bias": (
            lambda a, b, c: P.attn_apply(a, b, b, key_bias=c),
            r(1, 512, 4, 32),
            r(1, 4, 32, 32),
            torch.randn(1, 4, 32, device=d, requires_grad=True),
        ),
    }


@pytest.mark.parametrize(
    "name",
    [
        "slice_attn_softmax_reduce",
        "slice_attn_flash_encode",
        "attn_lse_reduce",
        "attn_sdpa",
        "attn_apply",
        "attn_apply_bias",
        "layer_norm",
        "fused_mlp",
    ],
)
def test_compiled_backward_is_the_custom_op(name):
    if name == "fused_mlp" and not _backend.enabled():
        pytest.skip("fused_mlp has a backward op only on the backend")
    fn, *args = _inputs()[name]
    targets = _backward_targets(fn, *args)
    assert f"physicsnemo_ops.{name}_backward.default" in targets, sorted(targets)
