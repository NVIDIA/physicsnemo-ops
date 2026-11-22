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

"""attn_lse_reduce on CPU with extreme-logit inputs (not gpu-marked: runs on
machines without a GPU)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.torch


def _lse_reduce_oracle(q, k, v, scale):
    """fp64 out and natural-log LSE."""
    logits = torch.einsum("bhsd,bhnd->bhsn", q.double(), k.double()) * scale
    lse = torch.logsumexp(logits, dim=-1)
    out = torch.einsum("bhsn,bhnd->bhsd", torch.exp(logits - lse[..., None]), v.double())
    return out, lse


@pytest.mark.parametrize("n", [1, 37])
def test_lse_reduce_cpu_all_logits_strongly_negative(n):
    from physicsnemo_ops.torch import attn_lse_reduce

    dim_head = 32
    q = torch.ones(1, 2, 8, dim_head)
    k = torch.full((1, 2, n, dim_head), -100.0 / dim_head)
    v = torch.randn(1, 2, n, dim_head)
    out, lse = attn_lse_reduce(q, k, v, scale=1.0, return_lse=True)
    torch.testing.assert_close(out, v.mean(dim=2, keepdim=True).expand(-1, -1, 8, -1))
    expected = -100.0 + torch.log(torch.tensor(float(n))).item()
    torch.testing.assert_close(lse, torch.full_like(lse, expected), atol=1e-4, rtol=0)


def test_lse_reduce_cpu_large_dynamic_range():
    from physicsnemo_ops.torch import attn_lse_reduce

    gen = torch.Generator().manual_seed(9)
    q = torch.randn(1, 2, 16, 32, generator=gen, dtype=torch.float64) * 6e4
    k = torch.randn(1, 2, 517, 32, generator=gen, dtype=torch.float64) * 1e-5
    v = torch.randn(1, 2, 517, 32, generator=gen, dtype=torch.float64)
    out, lse = attn_lse_reduce(q, k, v, scale=1.0, return_lse=True)
    ref_out, ref_lse = _lse_reduce_oracle(q, k, v, 1.0)
    err = (out.double() - ref_out).abs().max().item() / ref_out.abs().max().item()
    assert err < 1e-12
    assert (lse.double() - ref_lse).abs().max().item() < 1e-5


def test_frontend_raises_the_definition_errors():
    """Invalid calls raise the op definitions' errors, with or without a GPU."""
    from physicsnemo_ops.torch import attn_apply, attn_lse_reduce, attn_sdpa

    q, k = torch.randn(2, 4, 8, 16), torch.randn(2, 4, 12, 16)
    for fn in (attn_sdpa, attn_lse_reduce):
        with pytest.raises(TypeError, match="dtypes must match"):
            fn(q, k.double(), k.double())
        with pytest.raises(TypeError, match="unsupported dtype"):
            fn(q.long(), k.long(), k.long())
        with pytest.raises(ValueError, match="4-D"):
            fn(q[0], k[0], k[0])
        with pytest.raises(ValueError, match="k and v shapes"):
            fn(q, k, k[:, :, :8])
        with pytest.raises(ValueError, match="inconsistent"):
            fn(q, k[:, :2], k[:, :2])
        with pytest.raises(ValueError, match="finite"):
            fn(q, k, k, scale=float("nan"))
    kq = q.transpose(1, 2)
    with pytest.raises(ValueError, match="k and v shapes"):
        attn_apply(kq, k, k[:, :, :8])
    with pytest.raises(ValueError, match="finite"):
        attn_apply(kq, k, k, scale=float("inf"))
    # A key bias does not bypass the operand checks.
    with pytest.raises(ValueError, match="inconsistent"):
        attn_apply(kq, k[:1], k[:1], key_bias=torch.zeros(1, 4, 12))
