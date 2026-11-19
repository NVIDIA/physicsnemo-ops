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

"""
Torch-side dispatch helpers shared by every op.

Each op owns a :class:`~physicsnemo_ops._core.dispatch.Dispatch` table and a
``torch.library.custom_op``. Three call routes reach the implementations:

* eager, no transform active: the op's validated arguments go straight to the
  dispatch table (skips the custom-op machinery);
* any dispatch feature (autograd, vmap, dispatch modes, subclasses): the
  custom op, which calls the dispatch table at run time;
* torch.compile tracing: :func:`traced_call` picks an implementation from
  static facts; ``inline`` ones (framework code) are traced through so the
  compiler sees and can fuse them, others become one opaque custom-op node.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from physicsnemo_ops._core.dispatch import Dispatch

# Private/dispatch-state probes, with graceful fallbacks: if a future torch
# removes one, we conservatively route everything through the custom op.
_functorch_active = getattr(torch._C, "_are_functorch_transforms_active", lambda: True)
_dispatch_mode_depth = getattr(torch._C, "_len_torch_dispatch_stack", lambda: 1)
_jit_is_tracing = getattr(torch.jit, "is_tracing", lambda: True)


def traced_call(impls: Dispatch, custom_op: Callable[..., Any], *args: Any) -> Any:
    """
    Call an op while torch.compile traces it.

    Parameters
    ----------
    impls : Dispatch
        The op's implementations.
    custom_op : Callable
        The op's ``torch.library.custom_op`` (opaque to the compiler).
    *args : Any
        The op's validated arguments (fake tensors while tracing).

    Returns
    -------
    Any
        The traced result: the inline implementation's ops, or one call of
        ``custom_op`` (which chooses again at run time).
    """
    impl = impls.select(*args)
    if impl.inline:
        return impl.fn(*args)
    return custom_op(*args)


def fresh_outputs(outputs: tuple[Any, ...], inputs: tuple[Any, ...]) -> tuple[Any, ...]:
    """
    Make custom-op outputs contiguous and free of aliases to the inputs.

    A custom op must not return (a view of) one of its inputs; composite
    paths can, e.g. a ``.contiguous()`` or ``.to()`` that is a no-op.

    Parameters
    ----------
    outputs : tuple
        The op's results (tensors).
    inputs : tuple
        The op's arguments (tensors, None, or other values).

    Returns
    -------
    tuple
        The results, each contiguous and cloned if it shares storage with an
        input or with an earlier result.
    """
    ids = {id(t) for t in inputs if isinstance(t, torch.Tensor)}
    storages = {
        t.untyped_storage().data_ptr() for t in inputs if isinstance(t, torch.Tensor) and t.numel()
    }
    out = []
    for t in outputs:
        t = t.contiguous()
        if not t.numel():
            t = torch.empty_like(t)  # empty tensors carry no storage to compare
        elif id(t) in ids or t.untyped_storage().data_ptr() in storages:
            t = t.clone()
        if t.numel():
            storages.add(t.untyped_storage().data_ptr())
        ids.add(id(t))
        out.append(t)
    return tuple(out)
