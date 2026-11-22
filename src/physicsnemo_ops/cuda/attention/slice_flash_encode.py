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


"""Generic CUDA-array ``slice_attn_flash_encode``, run through the torch frontend."""

from __future__ import annotations

from typing import Any

from physicsnemo_ops._core import as_device_view, resolve_stream
from physicsnemo_ops.ops.slice_flash_encode import SLICE_ATTN_FLASH_ENCODE


def slice_attn_flash_encode(
    x_mid: Any,
    fx_mid: Any,
    w_slice: Any,
    bias: Any,
    inv_tau: Any,
    *,
    high_precision: bool = True,
    stream: int | None = None,
) -> tuple[Any, Any]:
    """
    Slice encode from the slice projection: the op computes the slice logits too.

    ``logits = (x_mid . w_slice^T + bias) * inv_tau[h]``, then as
    ``slice_attn_softmax_reduce``: ``p = softmax_S(logits)``,
    ``acc = sum_n p * fx_mid`` and ``colsum = sum_n p``. Both sums are
    UNNORMALIZED: divide them to get the slice tokens. Use it when the slice
    logits are one linear projection shared by the heads.

    Parameters
    ----------
    x_mid : array-like (CUDA)
        Features that decide each token's slices, shape (B, N, H, D).
    fx_mid : array-like (CUDA)
        Features to pool, shape (B, N, H, D).
    w_slice : array-like (CUDA)
        Slice projection weight, shape (S, D), shared by the heads.
    bias : array-like (CUDA)
        Slice projection bias, shape (S,).
    inv_tau : array-like (CUDA)
        Inverse temperature per head, ``H`` elements in any shape.
    high_precision : bool, optional
        As in the torch frontend (it only affects a backward pass).
    stream : int, optional
        Raw cudaStream_t handle. Defaults to the producing provider's
        current stream.

    Returns
    -------
    tuple of array-like (CUDA)
        ``(acc [B, H, S, D], colsum [B, H, S])``, float32 (float64 for
        float64 ``x_mid``).
    """
    from physicsnemo_ops import torch as pno_torch

    from .. import _via_torch

    launch_stream = stream if stream is not None else resolve_stream(x_mid)
    arrays = (x_mid, fx_mid, w_slice, bias, inv_tau)
    SLICE_ATTN_FLASH_ENCODE.validate(*(as_device_view(a, launch_stream) for a in arrays))
    return _via_torch.call(  # type: ignore[no-any-return]
        lambda *a: pno_torch.slice_attn_flash_encode(*a, high_precision=high_precision),
        arrays,
        stream=launch_stream,
    )
