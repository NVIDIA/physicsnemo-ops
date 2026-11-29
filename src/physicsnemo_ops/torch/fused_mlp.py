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
Torch custom-op frontend for ``fused_mlp``.

A ``torch.library.custom_op`` (compile-safe via ``register_fake``) with a CPU
implementation, autograd, a vmap rule that folds the mapped axis into the row
axis, and a dispatch fast path. The autograd backward runs on the backend
when it serves the call; otherwise a composite backward written in
differentiable torch ops runs, so double backward works on that path.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from jaxtyping import Float

import torch
from physicsnemo_ops import _backend
from physicsnemo_ops._core.dispatch import Dispatch
from physicsnemo_ops._core.precision import fused_mlp_backward, fused_mlp_route
from physicsnemo_ops.ops.fused_mlp import (
    _CPU_DTYPES,
    _CUDA_DTYPES,
    FUSED_MLP,
    Activation,
    backend_alignment,
    backend_max_layers,
    backend_serves,
    load_limits,
    require_backend_dtype,
    resolve_activation,
)
from physicsnemo_ops.torch._dispatch import needs_dispatcher
from physicsnemo_ops.torch._spec import dtype_code, spec

load_limits()  # before any torch.compile trace needs them


def fused_mlp(
    x: Float[torch.Tensor, "... in_features"],
    weights: Sequence[Float[torch.Tensor, "out_l in_l"]],
    biases: Sequence[Float[torch.Tensor, " out_l"] | None] | None = None,
    *,
    activation: str | int | Activation = "silu",
    last_activation: bool = False,
    negative_slope: float = 0.01,
    allow_tf32: bool = True,
    scale: float | None = None,
    residual: Float[torch.Tensor, "... out_features"] | None = None,
    out_dtype: torch.dtype | None = None,
) -> Float[torch.Tensor, "... out_features"]:
    """
    Stack of ``Linear -> act`` layers as one op.

    ``y = act(...act(act(x W_0^T + b_0) W_1^T + b_1)...)`` with the
    activation skipped after the last layer unless ``last_activation``.

    Parameters
    ----------
    x : Float[torch.Tensor, "... in_features"]
        Input; leading dimensions fold into the row axis.
    weights : Sequence[Float[torch.Tensor, "out_l in_l"]]
        One weight per layer, in ``nn.Linear`` layout; ``in_l`` chains from
        ``x``. In ``x``'s dtype, except inside an autocast region.
    biases : Sequence[Float[torch.Tensor, " out_l"] or None] or None, optional
        Per-layer biases; ``None`` entries (or ``None``) mean no bias.
    activation : str or int or Activation, optional
        ``"silu"`` (default), ``"relu"``, ``"leaky_relu"``, ``"gelu"``
        (erf), ``"gelu_tanh"``, ``"sigmoid"``, ``"tanh"``, ``"identity"``.
    last_activation : bool, optional
        Apply the activation after the last layer too.
    negative_slope : float, optional
        Slope for ``leaky_relu``.
    allow_tf32 : bool, optional
        Whether fp32 inputs may run on TF32 tensor cores (default True, ~1e-3
        relative error); False routes fp32 to strict torch math.
    scale : float or None, optional
        Epilogue: multiplies the MLP output (default 1).
    residual : Float[torch.Tensor, "... out_features"] or None, optional
        Epilogue: added after the scale; the output's shape, ``out_dtype``.
    out_dtype : torch.dtype or None, optional
        Epilogue: output dtype (default: x's, after autocast).

    Returns
    -------
    Float[torch.Tensor, "... out_features"]
        Output in ``x``'s dtype.

    Notes
    -----
    Inside an autocast region the op follows ``F.linear``: a float32 ``x``
    computes in the autocast dtype, and weights and biases in another float
    dtype are converted to ``x``'s. Outside one, dtypes must match.

    Runs on the backend when it serves the call; otherwise plain torch math.
    A training call whose backward the backend does not serve also runs in
    plain torch. Double backward uses a composite backward written in torch
    ops. ``PNO_FUSED_MLP_ROUTE`` picks the path: ``auto`` (default: the
    backend where it serves the call, else torch math), ``exact`` (strict
    torch math, TF32 off) or ``tensor`` (the backend on tensor cores; a call
    it cannot serve raises). On the eager backend path the parameter
    gradients of one call are views of a single buffer; the compiled and
    composite paths return separate tensors.
    """
    act = int(resolve_activation(activation))
    weights = list(weights)
    if biases is None:
        biases = [None] * len(weights)
    biases = list(biases)
    # Like F.linear: parameters may differ from x's dtype only inside an
    # autocast region, where they are converted to it.
    autocast = torch.is_autocast_enabled(x.device.type)
    _validate(x, weights, biases, act, last_activation, mixed_dtypes=autocast)
    # Autocast: like F.linear, an fp32 input inside an autocast region computes
    # in the autocast dtype (so a swapped-in fused_mlp returns the same dtype).
    if x.dtype == torch.float32 and autocast:
        target = torch.get_autocast_dtype(x.device.type)
        if dtype_code(target) in FUSED_MLP.data_dtypes:
            x = x.to(target)
    # Mixed dtypes (e.g. bf16 activations with fp32 parameters): follow
    # autocast's Linear semantics and compute in x's dtype.
    weights = [w if w.dtype == x.dtype else w.to(x.dtype) for w in weights]
    biases = [b if b is None or b.dtype == x.dtype else b.to(x.dtype) for b in biases]
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    if scale is not None or residual is not None or out_dtype is not None:
        # Epilogue: ``(y * scale + residual).to(out_dtype)``.
        from physicsnemo_ops.torch.epilogue import epilogue

        mlp = fused_mlp(
            x,
            weights,
            biases,
            activation=act,
            last_activation=last_activation,
            negative_slope=negative_slope,
            allow_tf32=allow_tf32,
        )
        return epilogue(mlp, residual=residual, scale=scale, out_dtype=out_dtype)
    needs_grad = torch.is_grad_enabled() and (
        x.requires_grad
        or any(w.requires_grad for w in weights)
        or any(b is not None and b.requires_grad for b in biases)
    )
    fused_mlp_route()  # validates the knob, backend or not
    route = fused_mlp_impls.select(
        x2,
        weights,
        biases,
        act,
        float(negative_slope),
        bool(last_activation),
        allow_tf32,
        needs_grad,
    )
    if route.name == "native":
        if x2.is_cuda and x2.dtype == torch.float32 and (_strict_fp32() or not allow_tf32):
            y: torch.Tensor = _StrictMlpFn.apply(
                x2,
                act,
                float(negative_slope),
                bool(last_activation),
                len(weights),
                *weights,
                *biases,
            )
        else:
            y = _reference_forward(x2, weights, biases, act, negative_slope, last_activation)
        return y.reshape(*lead, y.shape[-1])
    bias_tensors = [
        b if b is not None else torch.zeros(w.shape[0], dtype=w.dtype, device=w.device)
        for w, b in zip(weights, biases, strict=True)
    ]
    if torch.compiler.is_compiling() or needs_dispatcher(
        x2.detach(), *(w.detach() for w in weights), *(b.detach() for b in bias_tensors)
    ):
        # compile / functorch / dispatch modes / CPU: the custom op.
        y = _fused_mlp_op(
            x2, weights, bias_tensors, act, float(negative_slope), bool(last_activation)
        )
    elif needs_grad and fused_mlp_backward() == "backend":
        y = _FusedMlpFn.apply(
            x2,
            act,
            float(negative_slope),
            bool(last_activation),
            len(weights),
            *weights,
            *bias_tensors,
        )
    elif needs_grad:
        y = _fused_mlp_op(
            x2, weights, bias_tensors, act, float(negative_slope), bool(last_activation)
        )
    else:
        y = _impl_cuda(x2, weights, bias_tensors, act, negative_slope, last_activation)
    return y.reshape(*lead, y.shape[-1])


def _kernel_path(
    x: torch.Tensor, weights: Sequence[torch.Tensor], allow_tf32: bool, needs_grad: bool
) -> bool:
    """
    Decide whether the backend serves this call.

    Parameters
    ----------
    x : torch.Tensor
        2-D input.
    weights : Sequence[torch.Tensor]
        Per-layer weights.
    allow_tf32 : bool
        Whether fp32 may run on TF32 tensor cores.
    needs_grad : bool
        Whether any operand requires a gradient.

    Returns
    -------
    bool
        False when plain torch math must run instead. A training call whose
        backward the backend does not serve runs entirely in torch.
    """
    route = fused_mlp_route()
    code = dtype_code(x.dtype)
    if not x.is_cuda:
        if route == "tensor":
            raise ValueError("fused_mlp: PNO_FUSED_MLP_ROUTE=tensor needs a CUDA input")
        limit = backend_max_layers()
        return code in _CPU_DTYPES and (limit is None or len(weights) <= limit)
    if route == "exact":
        return False
    ok = code in _CUDA_DTYPES
    why = f"dtype {x.dtype}"
    if ok and x.dtype == torch.float32 and not allow_tf32:
        ok, why = False, "float32 with allow_tf32=False (use route exact)"
    if ok:
        widths = _widths(x, weights)
        ok = backend_serves(code, widths, False)
        if ok and needs_grad and fused_mlp_backward() == "backend":
            ok = backend_serves(code, widths, True)
        why = f"widths {widths}"
    if not ok and route == "tensor":
        raise ValueError(
            "fused_mlp: PNO_FUSED_MLP_ROUTE=tensor but no tensor-core kernel serves this call "
            f"({why})"
        )
    return ok


# The public function picks a route from the selected implementation's name
# (the backend route has eager autograd fast paths around the custom op).
fused_mlp_impls = Dispatch("fused_mlp")


@fused_mlp_impls.register(
    "backend",
    priority=30,
    supports=lambda x, weights, biases, act, slope, last_act, allow_tf32=True, needs_grad=False: (
        _backend.enabled() and _kernel_path(x, weights, allow_tf32, needs_grad)
    ),
)
def _backend_forward(x, weights, biases, act, slope, last_act, allow_tf32=True, needs_grad=False):
    """
    Run the forward on the backend (CUDA or CPU).

    Parameters
    ----------
    x : torch.Tensor
        Input ``[n, in_features]``.
    weights, biases : Sequence[torch.Tensor]
        Per-layer weights and (zero-filled) biases.
    act : int
        `Activation` code.
    slope : float
        Leaky-ReLU slope.
    last_act : bool
        Activate after the last layer.
    allow_tf32, needs_grad : bool, optional
        Routing facts (used by ``supports`` only).

    Returns
    -------
    torch.Tensor
        ``[n, out_features]``.
    """
    if x.is_cuda:
        return _impl_cuda(x, weights, biases, act, slope, last_act)
    return _impl_cpu(x, weights, biases, act, slope, last_act)


@fused_mlp_impls.register("native", priority=10, inline=True)
def _native_forward(x, weights, biases, act, slope, last_act, allow_tf32=True, needs_grad=False):
    """
    Run plain torch math (``F.linear`` + activation per layer).

    Parameters
    ----------
    x : torch.Tensor
        Input ``[n, in_features]``.
    weights, biases : Sequence[torch.Tensor]
        Per-layer weights and biases (None entries allowed).
    act : int
        `Activation` code.
    slope : float
        Leaky-ReLU slope.
    last_act : bool
        Activate after the last layer.
    allow_tf32, needs_grad : bool, optional
        Routing facts (unused).

    Returns
    -------
    torch.Tensor
        ``[n, out_features]``.
    """
    return _reference_forward(x, weights, biases, act, slope, last_act)


def _validate(
    x: torch.Tensor,
    weights: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
    act: int,
    last_act: bool,
    mixed_dtypes: bool = False,
) -> None:
    """
    Validate a call through the op definition.

    Parameters
    ----------
    x : torch.Tensor
        Input ``[..., in_0]``.
    weights : Sequence[torch.Tensor]
        Per-layer weights.
    biases : Sequence[torch.Tensor or None]
        Per-layer biases.
    act : int
        `Activation` code.
    last_act : bool
        Activate after the last layer.
    mixed_dtypes : bool, optional
        Weights and biases may differ from x's dtype (the caller converts them).

    Raises
    ------
    TypeError
        If the definition rejects a dtype.
    ValueError
        If the definition rejects a shape, device, or layer count.
    """
    FUSED_MLP.validate(
        spec(x),
        [spec(w) for w in weights],
        [spec(b) if b is not None else None for b in biases],
        act,
        last_act,
        mixed_dtypes=mixed_dtypes,
    )


def _strict_fp32() -> bool:
    """
    Report whether the call must avoid tensor cores.

    Returns
    -------
    bool
        True under ``PNO_FUSED_MLP_ROUTE=exact``.
    """
    return fused_mlp_route() == "exact"


# --------------------------------------------------------------- CUDA impl
def _widths(x: torch.Tensor, weights: Sequence[torch.Tensor]) -> list[int]:
    """
    Layer widths ``[in_0, out_0, ..., out_{L-1}]``.

    Parameters
    ----------
    x : torch.Tensor
        Input ``[n, in_0]``.
    weights : Sequence[torch.Tensor]
        Per-layer ``(out, in)`` weights.

    Returns
    -------
    list of int
        The width chain.
    """
    return [x.shape[1], *(w.shape[0] for w in weights)]


def _out_shape(x: torch.Tensor, weights: Sequence[torch.Tensor]) -> tuple[int, ...]:
    """
    Output shape, from the op definition.

    Parameters
    ----------
    x : torch.Tensor
        Input ``[..., in_0]``.
    weights : Sequence[torch.Tensor]
        Per-layer ``(out, in)`` weights.

    Returns
    -------
    tuple of int
        ``(..., out_{L-1})``.
    """
    shape: tuple[int, ...] = FUSED_MLP.abstract_eval(
        tuple(x.shape), dtype_code(x.dtype), weights[-1].shape[0]
    )[0]
    return shape


def _aligned(t: torch.Tensor) -> torch.Tensor:
    """
    Return ``t`` in the memory layout the backend accepts.

    Parameters
    ----------
    t : torch.Tensor
        Row-major operand.

    Returns
    -------
    torch.Tensor
        ``t`` itself when already suitable, else a fresh contiguous copy.
    """
    t = t.contiguous()
    if t.data_ptr() % backend_alignment() != 0:
        t = t.clone()
    return t


def _workspace(nbytes: int, device: torch.device) -> tuple[int, torch.Tensor | None]:
    """
    Allocate backend scratch memory from the caching allocator.

    Parameters
    ----------
    nbytes : int
        Bytes the backend requests (0 = none).
    device : torch.device
        Device of the operands.

    Returns
    -------
    tuple
        ``(pointer, keepalive)``; the pointer is 0 when nothing is needed.
    """
    if nbytes <= 0:
        return 0, None
    buf = torch.empty(nbytes, dtype=torch.uint8, device=device)
    return buf.data_ptr(), buf


def _impl_cuda(
    x: torch.Tensor,
    weights: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor],
    act: int,
    slope: float,
    last_act: bool,
) -> torch.Tensor:
    """
    Run the backend forward on CUDA.

    Parameters
    ----------
    x : torch.Tensor
        Input ``[n, in_0]`` (made contiguous).
    weights : Sequence[torch.Tensor]
        Per-layer ``(out, in)`` weights in nn.Linear layout.
    biases : Sequence[torch.Tensor]
        Per-layer biases (zeros when absent).
    act : int
        `Activation` code.
    slope : float
        Leaky-ReLU slope.
    last_act : bool
        Activate after the last layer.

    Returns
    -------
    torch.Tensor
        ``y [n, out_{L-1}]`` in x's dtype.
    """
    from physicsnemo_ops import _C

    code = dtype_code(x.dtype)
    require_backend_dtype(code, cuda=True)
    _validate(x, weights, biases, act, last_act)
    if x.dim() != 2:  # the public function folds leading dimensions into rows
        raise ValueError("fused_mlp: x must be 2-D [n, in_features]")
    x = _aligned(x)
    ws = [_aligned(w) for w in weights]
    bs = [_aligned(b) for b in biases]
    widths = _widths(x, ws)
    if not backend_serves(code, widths, False):
        _backend.module()  # BackendUnavailable when the backend is not in use
        raise ValueError("fused_mlp: the backend does not serve this configuration")
    y = torch.empty(_out_shape(x, ws), dtype=x.dtype, device=x.device)
    scratch_bytes = int(
        _C.fused_mlp_fwd_workspace_size(
            x.shape[0], int(code), widths, int(act), float(slope), bool(last_act)
        )
    )
    scratch_ptr, _keep = _workspace(scratch_bytes, x.device)
    _C.fused_mlp_fwd(
        y.data_ptr(),
        x.data_ptr(),
        x.shape[0],
        widths,
        [w.data_ptr() for w in ws],
        [b.data_ptr() for b in bs],
        int(code),
        int(act),
        float(slope),
        bool(last_act),
        scratch_ptr,
        scratch_bytes,
        torch.cuda.current_stream(x.device).cuda_stream,
        x.device.index,
    )
    return y


def _impl_cuda_backward(
    x: torch.Tensor,
    weights: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor],
    act: int,
    slope: float,
    last_act: bool,
    grad_out: torch.Tensor,
    grad_dtype: torch.dtype | None = None,
    flat: bool = True,
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    """
    Run the backend backward on CUDA.

    Parameters
    ----------
    x : torch.Tensor
        Input ``[n, in_0]``.
    weights : Sequence[torch.Tensor]
        Per-layer weights.
    biases : Sequence[torch.Tensor]
        Per-layer biases (zeros when absent).
    act : int
        `Activation` code.
    slope : float
        Leaky-ReLU slope.
    last_act : bool
        Activate after the last layer.
    grad_out : torch.Tensor
        Cotangent ``[n, out_{L-1}]``.
    grad_dtype : torch.dtype or None, optional
        Dtype of dW/db: float32 (default) or x's dtype.
    flat : bool, optional
        Carve dW/db out of one allocation (views); custom ops may not return
        aliasing outputs, so the custom-op path passes False.

    Returns
    -------
    tuple
        ``(dx, [dW_l], [db_l])``.
    """
    from physicsnemo_ops import _C

    x = _aligned(x)
    grad_out = _aligned(grad_out)
    ws = [_aligned(w) for w in weights]
    bs = [_aligned(b) for b in biases]
    widths = _widths(x, ws)
    code = int(dtype_code(x.dtype))
    if not backend_serves(dtype_code(x.dtype), widths, True):
        _backend.module()  # BackendUnavailable when the backend is not in use
        raise ValueError("fused_mlp: the backend does not serve this backward")
    gdt = torch.float32 if grad_dtype is None else grad_dtype
    dx = torch.empty_like(x)
    # One allocation for every dW/db.
    if flat:
        sizes = [w.shape[0] * w.shape[1] for w in ws] + [w.shape[0] for w in ws]
        buf = torch.empty(sum(sizes), dtype=gdt, device=x.device)
        parts = torch.split(buf, sizes)
        dws = [parts[i].view(w.shape) for i, w in enumerate(ws)]
        dbs = list(parts[len(ws) :])
    else:
        dws = [torch.empty(w.shape, dtype=gdt, device=x.device) for w in ws]
        dbs = [torch.empty(w.shape[0], dtype=gdt, device=x.device) for w in ws]
    scratch_bytes = int(
        _C.fused_mlp_bwd_workspace_size(
            x.shape[0], code, widths, int(act), float(slope), bool(last_act), x.device.index
        )
    )
    scratch_ptr, _keep = _workspace(scratch_bytes, x.device)
    _C.fused_mlp_bwd(
        dx.data_ptr(),
        [t.data_ptr() for t in dws],
        [t.data_ptr() for t in dbs],
        x.data_ptr(),
        grad_out.data_ptr(),
        x.shape[0],
        widths,
        [w.data_ptr() for w in ws],
        [b.data_ptr() for b in bs],
        code,
        int(act),
        float(slope),
        bool(last_act),
        scratch_ptr,
        scratch_bytes,
        torch.cuda.current_stream(x.device).cuda_stream,
        x.device.index,
        -1 if gdt == torch.float32 else int(dtype_code(gdt)),
    )
    return dx, dws, dbs


def _impl_cpu(
    x: torch.Tensor,
    weights: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor],
    act: int,
    slope: float,
    last_act: bool,
) -> torch.Tensor:
    """
    Backend forward on host tensors (f32/f64).

    Parameters
    ----------
    x : torch.Tensor
        Input ``[n, in_0]``.
    weights : Sequence[torch.Tensor]
        Per-layer weights.
    biases : Sequence[torch.Tensor]
        Per-layer biases.
    act : int
        `Activation` code.
    slope : float
        Leaky-ReLU slope.
    last_act : bool
        Activate after the last layer.

    Returns
    -------
    torch.Tensor
        ``y [n, out_{L-1}]``.
    """
    from physicsnemo_ops import _C

    code = dtype_code(x.dtype)
    require_backend_dtype(code, cuda=False)
    x = x.contiguous()
    ws = [w.contiguous() for w in weights]
    bs = [b.contiguous() for b in biases]
    widths = _widths(x, ws)
    y = torch.empty(_out_shape(x, ws), dtype=x.dtype)
    _C.fused_mlp_fwd_cpu(
        y.data_ptr(),
        x.data_ptr(),
        x.shape[0],
        widths,
        [w.data_ptr() for w in ws],
        [b.data_ptr() for b in bs],
        int(code),
        int(act),
        float(slope),
        bool(last_act),
    )
    return y


# ----------------------------------------------------------- composite math
def _act(z: torch.Tensor, act: int, slope: float) -> torch.Tensor:
    """
    Apply the activation ``act`` in native torch ops.

    Parameters
    ----------
    z : torch.Tensor
        Pre-activation.
    act : int
        `Activation` code.
    slope : float
        Negative slope for leaky ReLU.

    Returns
    -------
    torch.Tensor
        ``act(z)``.
    """
    a = Activation(act)
    if a == Activation.RELU:
        return torch.relu(z)
    if a == Activation.LEAKY_RELU:
        return torch.nn.functional.leaky_relu(z, slope)
    if a == Activation.SILU:
        return torch.nn.functional.silu(z)
    if a == Activation.GELU_TANH:
        return torch.nn.functional.gelu(z, approximate="tanh")
    if a == Activation.GELU_ERF:
        return torch.nn.functional.gelu(z)
    if a == Activation.SIGMOID:
        return torch.sigmoid(z)
    if a == Activation.TANH:
        return torch.tanh(z)
    return z


def _act_grad(z: torch.Tensor, act: int, slope: float) -> torch.Tensor:
    """
    Compute the activation derivative at ``z`` in native (differentiable) torch ops.

    Parameters
    ----------
    z : torch.Tensor
        Pre-activation.
    act : int
        `Activation` code.
    slope : float
        Negative slope for leaky ReLU.

    Returns
    -------
    torch.Tensor
        ``act'(z)``.
    """
    a = Activation(act)
    if a == Activation.RELU:
        return (z > 0).to(z.dtype)
    if a == Activation.LEAKY_RELU:
        return torch.where(z > 0, torch.ones_like(z), torch.full_like(z, slope))
    if a == Activation.SILU:
        s = torch.sigmoid(z)
        return s * (1 + z * (1 - s))
    if a == Activation.GELU_TANH:
        k = math.sqrt(2 / math.pi)
        u = k * (z + 0.044715 * z**3)
        t = torch.tanh(u)
        return 0.5 * (1 + t) + 0.5 * z * (1 - t * t) * k * (1 + 3 * 0.044715 * z * z)
    if a == Activation.GELU_ERF:
        return 0.5 * (1 + torch.erf(z / math.sqrt(2))) + z * torch.exp(-0.5 * z * z) / math.sqrt(
            2 * math.pi
        )
    if a == Activation.SIGMOID:
        s = torch.sigmoid(z)
        return s * (1 - s)
    if a == Activation.TANH:
        t = torch.tanh(z)
        return 1 - t * t
    return torch.ones_like(z)


class _Tf32Gemms:
    """
    Pin torch's TF32 GEMM flag inside the composite paths.

    Parameters
    ----------
    tf32 : bool
        The value ``torch.backends.cuda.matmul.allow_tf32`` takes inside the
        block (restored on exit).

    Notes
    -----
    The flag is process-global, so another thread's GEMMs see it while the
    block runs.
    """

    def __init__(self, tf32: bool):
        self._tf32 = tf32
        self._saved = torch.backends.cuda.matmul.allow_tf32

    def __enter__(self):
        """
        Set the TF32 flag.

        Returns
        -------
        _Tf32Gemms
            The guard itself.
        """
        self._saved = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = self._tf32
        return self

    def __exit__(self, *exc):
        """
        Restore the saved TF32 flag.

        Parameters
        ----------
        *exc : object
            Exception triple (unused).

        Returns
        -------
        bool
            Always False (exceptions propagate).
        """
        torch.backends.cuda.matmul.allow_tf32 = self._saved
        return False


def _reference_forward(
    x: torch.Tensor,
    weights: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
    act: int,
    slope: float,
    last_act: bool,
) -> torch.Tensor:
    """
    Plain torch forward (fallback and reference).

    Parameters
    ----------
    x : torch.Tensor
        Input ``[..., in_features]``.
    weights : Sequence[torch.Tensor]
        Per-layer ``(out, in)`` weights.
    biases : Sequence[torch.Tensor or None]
        Per-layer biases.
    act : int
        `Activation` code.
    slope : float
        Leaky-ReLU slope.
    last_act : bool
        Activate after the last layer.

    Returns
    -------
    torch.Tensor
        ``[..., out_features]``.
    """
    h = x
    n_layers = len(weights)
    for l, (w, b) in enumerate(zip(weights, biases, strict=True)):
        h = torch.nn.functional.linear(h, w, b)
        if l < n_layers - 1 or last_act:
            h = _act(h, act, slope)
    return h


def _composite_backward(
    x: torch.Tensor,
    weights: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor],
    act: int,
    slope: float,
    last_act: bool,
    grad_out: torch.Tensor,
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    """
    Composite backward in differentiable torch ops.

    Parameters
    ----------
    x : torch.Tensor
        Input ``[n, in_features]``.
    weights : Sequence[torch.Tensor]
        Per-layer ``(out, in)`` weights.
    biases : Sequence[torch.Tensor]
        Per-layer biases (zeros when the layer has none).
    act : int
        `Activation` code.
    slope : float
        Leaky-ReLU slope.
    last_act : bool
        Activate after the last layer.
    grad_out : torch.Tensor
        Cotangent ``[n, out_features]``.

    Returns
    -------
    tuple
        ``(dx, [dW_l], [db_l])``.
    """
    n_layers = len(weights)
    hs = [x]
    zs = []
    h = x
    for l, (w, b) in enumerate(zip(weights, biases, strict=True)):
        z = torch.nn.functional.linear(h, w, b)
        zs.append(z)
        if l < n_layers - 1 or last_act:
            h = _act(z, act, slope)
        else:
            h = z
        hs.append(h)
    g = grad_out * _act_grad(zs[-1], act, slope) if last_act else grad_out
    # The ignores carry unused-ignore so type checking passes with or without torch installed.
    dws: list[torch.Tensor] = [None] * n_layers  # type: ignore[list-item, unused-ignore]
    dbs: list[torch.Tensor] = [None] * n_layers  # type: ignore[list-item, unused-ignore]
    for l in range(n_layers - 1, -1, -1):
        dws[l] = g.transpose(0, 1) @ hs[l]
        dbs[l] = g.sum(0)
        g = g @ weights[l]
        if l > 0:
            g = g * _act_grad(zs[l - 1], act, slope)
    return g, dws, dbs


# ------------------------------------------------------------- custom op
@torch.library.custom_op("physicsnemo_ops::fused_mlp", mutates_args=(), device_types="cuda")
def _fused_mlp_op(
    x: torch.Tensor,
    weights: list[torch.Tensor],
    biases: list[torch.Tensor],
    act: int,
    slope: float,
    last_act: bool,
) -> torch.Tensor:
    """
    Fused MLP forward (``physicsnemo_ops::fused_mlp`` CUDA entry point).

    Parameters
    ----------
    x : torch.Tensor
        Input ``[n, in_features]``.
    weights : list of torch.Tensor
        Per-layer ``(out, in)`` weights (nn.Linear layout).
    biases : list of torch.Tensor
        Per-layer ``(out,)`` biases (zeros when the layer has none).
    act : int
        `Activation` code.
    slope : float
        Negative slope for leaky ReLU.
    last_act : bool
        Whether the activation follows the last layer.

    Returns
    -------
    torch.Tensor
        ``[n, out_features]`` in x's dtype.
    """
    return _impl_cuda(x, weights, biases, act, slope, last_act)


@_fused_mlp_op.register_kernel("cpu")
def _(x, weights, biases, act, slope, last_act):
    """CPU kernel for ``physicsnemo_ops::fused_mlp``."""
    return _impl_cpu(x, weights, biases, act, slope, last_act)


@_fused_mlp_op.register_fake
def _(x, weights, biases, act, slope, last_act):
    """Fake-tensor shape inference rule for torch.compile."""
    return x.new_empty(_out_shape(x, weights))


def _setup_context(ctx, inputs, output) -> None:
    """
    Save the autograd state needed by ``_backward``.

    Parameters
    ----------
    ctx : torch.autograd.function.FunctionCtx
        Autograd context to stash state on.
    inputs : tuple
        Forward inputs ``(x, weights, biases, act, slope, last_act)``.
    output : torch.Tensor
        Forward output (unused).
    """
    x, weights, biases, act, slope, last_act = inputs
    ctx.save_for_backward(x, *weights, *biases)
    ctx.n_layers = len(weights)
    ctx.act = act
    ctx.slope = slope
    ctx.last_act = last_act


def _backward(ctx, grad_out):
    """
    Compute ``(dx, dW, db)`` on the backend or with the composite backward.

    Parameters
    ----------
    ctx : torch.autograd.function.FunctionCtx
        Context populated by ``_setup_context``.
    grad_out : torch.Tensor
        Gradient of the loss with respect to the op's output.

    Returns
    -------
    tuple
        Gradients for ``(x, weights, biases, act, slope, last_act)``.
    """
    saved = ctx.saved_tensors
    x = saved[0]
    weights = list(saved[1 : 1 + ctx.n_layers])
    biases = list(saved[1 + ctx.n_layers :])
    widths = _widths(x, weights)
    fused = (
        x.is_cuda
        and fused_mlp_backward() == "backend"
        and dtype_code(x.dtype) in _CUDA_DTYPES
        and backend_serves(dtype_code(x.dtype), widths, True)
        and not torch.is_grad_enabled()  # double backward needs the composite path
    )
    if fused:
        outs = _fused_mlp_bwd_op(x, weights, biases, ctx.act, ctx.slope, ctx.last_act, grad_out)
        n = ctx.n_layers
        return outs[0], list(outs[1 : 1 + n]), list(outs[1 + n :]), None, None, None
    with _Tf32Gemms(not _strict_fp32()):
        dx, dws, dbs = _composite_backward(
            x, weights, biases, ctx.act, ctx.slope, ctx.last_act, grad_out
        )
    return dx, dws, dbs, None, None, None


@torch.library.custom_op(
    "physicsnemo_ops::fused_mlp_backward", mutates_args=(), device_types="cuda"
)
def _fused_mlp_bwd_op(
    x: torch.Tensor,
    weights: list[torch.Tensor],
    biases: list[torch.Tensor],
    act: int,
    slope: float,
    last_act: bool,
    grad_out: torch.Tensor,
) -> list[torch.Tensor]:
    """
    Fused MLP backward (``physicsnemo_ops::fused_mlp_backward`` CUDA entry point).

    Parameters
    ----------
    x : torch.Tensor
        Input ``[n, in_features]``.
    weights : list of torch.Tensor
        Per-layer ``(out, in)`` weights.
    biases : list of torch.Tensor
        Per-layer ``(out,)`` biases.
    act : int
        `Activation` code.
    slope : float
        Negative slope for leaky ReLU.
    last_act : bool
        Whether the activation follows the last layer.
    grad_out : torch.Tensor
        Cotangent ``[n, out_features]``.

    Returns
    -------
    list of torch.Tensor
        ``[dx, dW_0, ..., dW_{L-1}, db_0, ..., db_{L-1}]``; dW/db in the
        parameter dtype.
    """
    dx, dws, dbs = _impl_cuda_backward(
        x, weights, biases, act, slope, last_act, grad_out, grad_dtype=weights[0].dtype, flat=False
    )
    return [dx, *dws, *dbs]


@_fused_mlp_bwd_op.register_fake
def _(x, weights, biases, act, slope, last_act, grad_out):
    """Fake-tensor shape inference rule for the backward op."""
    # Contiguous like the real op.
    return [
        x.new_empty(x.shape),
        *(w.new_empty(w.shape) for w in weights),
        *(b.new_empty(b.shape) for b in biases),
    ]


_fused_mlp_op.register_autograd(_backward, setup_context=_setup_context)


@_fused_mlp_op.register_vmap
def _(info, in_dims, x, weights, biases, act, slope, last_act):
    """Vmap rule: the mapped axis of x folds into the row axis."""
    x_dim, w_dims, b_dims = in_dims[0], in_dims[1], in_dims[2]
    if any(d is not None for d in (w_dims or [])) or any(d is not None for d in (b_dims or [])):
        raise NotImplementedError("vmap over fused_mlp weights/biases is not supported")
    if x_dim is None:
        return _fused_mlp_op(x, weights, biases, act, slope, last_act), None
    xb = x.movedim(x_dim, 0)
    bsz = xb.shape[0]
    y = _fused_mlp_op(xb.reshape(-1, xb.shape[-1]), weights, biases, act, slope, last_act)
    return y.reshape(bsz, -1, y.shape[-1]), 0


# --------------------------------------------------------------- public
class _FusedMlpFn(torch.autograd.Function):  # type: ignore[misc, unused-ignore]
    """
    Eager training fast path: plain autograd.Function around the backend.

    Skips the custom-op dispatch machinery (which stays in place for
    torch.compile / functorch, where it is required).
    """

    @staticmethod
    def forward(ctx, x, act, slope, last_act, n_layers, *params):
        """
        Run the backend forward and stash x and the parameters.

        Parameters
        ----------
        ctx : torch.autograd.function.FunctionCtx
            Autograd context.
        x : torch.Tensor
            Input ``[n, in_features]``.
        act : int
            `Activation` code.
        slope : float
            Leaky-ReLU slope.
        last_act : bool
            Activate after the last layer.
        n_layers : int
            Number of layers (``params`` holds the weights then the biases).
        *params : torch.Tensor
            ``weights + biases``.

        Returns
        -------
        torch.Tensor
            ``[n, out_features]``.
        """
        weights = list(params[:n_layers])
        biases = list(params[n_layers:])
        y = _impl_cuda(x, weights, biases, act, slope, last_act)
        ctx.save_for_backward(x, *weights, *biases)
        ctx.meta = (act, slope, last_act, n_layers)
        return y

    @staticmethod
    def backward(ctx, grad_out):
        """
        Run the backward from the x and parameters saved by ``forward``.

        Parameters
        ----------
        ctx : torch.autograd.function.FunctionCtx
            Autograd context.
        grad_out : torch.Tensor
            Cotangent ``[n, out_features]``.

        Returns
        -------
        tuple
            Gradients for ``(x, act, slope, last_act, n_layers, *params)``.
        """
        act, slope, last_act, n_layers = ctx.meta
        saved = ctx.saved_tensors
        x = saved[0]
        weights = list(saved[1 : 1 + n_layers])
        biases = list(saved[1 + n_layers :])
        if torch.is_grad_enabled():
            # create_graph=True: the composite (differentiable) backward.
            with _Tf32Gemms(not _strict_fp32()):
                dx, dws, dbs = _composite_backward(
                    x, weights, biases, act, slope, last_act, grad_out
                )
            return (dx, None, None, None, None, *dws, *dbs)
        dx, dws, dbs = _impl_cuda_backward(
            x, weights, biases, act, slope, last_act, grad_out, grad_dtype=weights[0].dtype
        )
        return (dx, None, None, None, None, *dws, *dbs)


class _StrictMlpFn(torch.autograd.Function):  # type: ignore[misc, unused-ignore]
    """
    Plain torch fp32 CUDA math with TF32 off in the forward AND the backward.

    Plain autograd would run the backward GEMMs under whatever TF32 flag is
    set when ``backward()`` runs; ``PNO_FUSED_MLP_ROUTE=exact`` and
    ``allow_tf32=False`` promise strict fp32 for both.
    """

    @staticmethod
    def forward(ctx, x, act, slope, last_act, n_layers, *params):
        """
        Run the strict forward and stash x and the parameters.

        Parameters
        ----------
        ctx : torch.autograd.function.FunctionCtx
            Autograd context.
        x : torch.Tensor
            Input ``[n, in_features]``.
        act : int
            `Activation` code.
        slope : float
            Leaky-ReLU slope.
        last_act : bool
            Activate after the last layer.
        n_layers : int
            Number of layers (``params`` holds the weights then the biases).
        *params : torch.Tensor or None
            ``weights + biases`` (None for a layer without bias).

        Returns
        -------
        torch.Tensor
            ``[n, out_features]``.
        """
        weights = list(params[:n_layers])
        biases = list(params[n_layers:])
        with _Tf32Gemms(False):
            y = _reference_forward(x, weights, biases, act, slope, last_act)
        ctx.has_bias = [b is not None for b in biases]
        ctx.save_for_backward(x, *weights, *(b for b in biases if b is not None))
        ctx.meta = (act, slope, last_act, n_layers)
        return y

    @staticmethod
    def backward(ctx, grad_out):
        """
        Run the composite backward with TF32 off (differentiable).

        Parameters
        ----------
        ctx : torch.autograd.function.FunctionCtx
            Autograd context.
        grad_out : torch.Tensor
            Cotangent ``[n, out_features]``.

        Returns
        -------
        tuple
            Gradients for ``(x, act, slope, last_act, n_layers, *params)``.
        """
        act, slope, last_act, n_layers = ctx.meta
        saved = ctx.saved_tensors
        x, weights, present = saved[0], list(saved[1 : 1 + n_layers]), iter(saved[1 + n_layers :])
        # Absent biases recompute as zeros; their gradients are dropped.
        biases = [
            next(present) if has else torch.zeros(w.shape[0], dtype=w.dtype, device=w.device)
            for w, has in zip(weights, ctx.has_bias, strict=True)
        ]
        with _Tf32Gemms(False):
            dx, dws, dbs = _composite_backward(x, weights, biases, act, slope, last_act, grad_out)
        db_out = [db if has else None for db, has in zip(dbs, ctx.has_bias, strict=True)]
        return (dx, None, None, None, None, *dws, *db_out)
