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
``torch.compile`` backend that rewrites user graphs onto physicsnemo-ops.

Opt-in: ``torch.compile(model, backend="physicsnemo")`` once this module is
imported (or ``backend=physicsnemo_ops.torch.compiler.backend``). Before
handing the graph to Inductor, the backend rewrites, on Dynamo's torch-level
FX graph:

* ``linear -> act -> linear [-> act -> linear] [-> act]`` into ``fused_mlp``
  (two or more layers, up to the backend's limit; one activation kind,
  intermediates used once);
* the epilogue after a rewritten MLP: ``* s``, ``+ r`` and ``.to(dtype)``
  into its ``scale`` / ``residual`` / ``out_dtype`` parameters;
* ``layer_norm(a + b)`` / ``rms_norm(a + b)`` (last-axis norm of a residual
  sum, the sum possibly used elsewhere) into the fused residual norm.

The rewritten calls trace like any op of this package: an implementation
is chosen from static facts, native ones inline (Inductor fuses them), backend
ones stay one opaque node. AOTAutograd runs after the rewrite, so training
works. A rewrite can change numerics (e.g. TF32 tensor cores in
``fused_mlp``); that is why it is opt-in.
"""

from __future__ import annotations

import contextlib
import operator
from collections.abc import Callable, Sequence
from typing import Any

import torch.fx

import torch

from ._dispatch import traced_call

#: Rewrite rules, in the order they run.
RULES = ("fused_mlp", "epilogue", "residual_norm")

# activation targets -> (fused_mlp activation name, kwarg reader)
_F = torch.nn.functional


def _gelu_name(node: torch.fx.Node) -> str:
    """
    Return the activation name of a gelu node.

    Parameters
    ----------
    node : torch.fx.Node
        A ``gelu`` call.

    Returns
    -------
    str
        ``"gelu"`` (erf) or ``"gelu_tanh"``.
    """
    approx = node.kwargs.get("approximate", node.args[1] if len(node.args) > 1 else "none")
    return "gelu_tanh" if approx == "tanh" else "gelu"


_ACTIVATIONS: dict[Any, Callable[[torch.fx.Node], str]] = {
    _F.silu: lambda n: "silu",
    _F.relu: lambda n: "relu",
    torch.relu: lambda n: "relu",
    _F.gelu: _gelu_name,
    torch.sigmoid: lambda n: "sigmoid",
    _F.sigmoid: lambda n: "sigmoid",
    torch.tanh: lambda n: "tanh",
    _F.tanh: lambda n: "tanh",
}
_LINEAR = (_F.linear,)
_ADD = (operator.add, torch.add)
_MUL = (operator.mul, torch.mul)
_NORMS = (_F.layer_norm, _F.rms_norm, torch.layer_norm, torch.rms_norm)


def _activation(node: torch.fx.Node) -> str | None:
    """
    Return the activation a node applies, if ``fused_mlp`` knows it.

    Parameters
    ----------
    node : torch.fx.Node
        Candidate node.

    Returns
    -------
    str or None
        The activation name, or None.
    """
    if node.op == "call_function" and node.target in _ACTIVATIONS:
        if node.kwargs.get("inplace", False):
            return None
        return _ACTIVATIONS[node.target](node)
    if node.op == "call_method" and node.target in ("relu", "sigmoid", "tanh"):
        return str(node.target)
    return None


def _sole_user(node: torch.fx.Node) -> torch.fx.Node | None:
    """
    Return the only user of a node, if it has exactly one.

    Parameters
    ----------
    node : torch.fx.Node
        Node.

    Returns
    -------
    torch.fx.Node or None
        Its user, or None.
    """
    users = list(node.users)
    return users[0] if len(users) == 1 else None


def _linear_args(node: torch.fx.Node) -> tuple[Any, Any, Any] | None:
    """
    Return ``(input, weight, bias)`` of a linear call, or None.

    Parameters
    ----------
    node : torch.fx.Node
        Candidate node.

    Returns
    -------
    tuple or None
        The arguments (bias None when absent).
    """
    if node.op != "call_function" or node.target not in _LINEAR:
        return None
    args = list(node.args) + [None] * (3 - len(node.args))
    x = node.kwargs.get("input", args[0])
    w = node.kwargs.get("weight", args[1])
    b = node.kwargs.get("bias", args[2])
    return x, w, b


def _meta(node: Any) -> torch.Tensor | None:
    """
    Return the example (fake) tensor Dynamo recorded for a node.

    Parameters
    ----------
    node : Any
        A node (or a constant).

    Returns
    -------
    torch.Tensor or None
        Its example value, when it is a tensor.
    """
    if not isinstance(node, torch.fx.Node):
        return None
    value = node.meta.get("example_value")
    return value if isinstance(value, torch.Tensor) else None


# ------------------------------------------------------------ rewritten calls


def pno_fused_mlp(
    x: torch.Tensor,
    weights: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
    activation: str,
    last_activation: bool,
    scale: float | None = None,
    residual: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """
    Run ``fused_mlp`` plus its epilogue, as the rewrite emits it.

    Parameters
    ----------
    x : torch.Tensor
        Input.
    weights, biases : Sequence[torch.Tensor]
        Per-layer parameters.
    activation : str
        Activation name.
    last_activation : bool
        Activate after the last layer.
    scale, residual, out_dtype : optional
        Epilogue terms.

    Returns
    -------
    torch.Tensor
        The MLP output after its epilogue.
    """
    from .epilogue import _epilogue_op, _validate, epilogue_impls
    from .fused_mlp import fused_mlp

    y = fused_mlp(
        x, list(weights), list(biases), activation=activation, last_activation=last_activation
    )
    if scale is None and residual is None and out_dtype is None:
        return y
    out_dtype = y.dtype if out_dtype is None else out_dtype
    _validate(y, None, residual, out_dtype)
    s = 1.0 if scale is None else float(scale)
    out: torch.Tensor = traced_call(
        epilogue_impls, _epilogue_op, y, None, residual, 0, 0.01, s, out_dtype
    )
    return out


def pno_residual_norm(
    a: torch.Tensor,
    b: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    eps: float,
    rms: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute ``norm(a + b)`` and ``a + b``, as the rewrite emits them.

    Parameters
    ----------
    a, b : torch.Tensor
        The residual sum's operands.
    weight, bias : torch.Tensor or None
        Norm parameters.
    eps : float
        Epsilon.
    rms : bool
        RMS norm.

    Returns
    -------
    tuple of torch.Tensor
        ``(out, h)``.
    """
    from .layer_norm import _layer_norm_op, _validate, layer_norm_impls

    _validate(a, weight, bias, b, rms)
    c = a.shape[-1]
    out, h, _, _ = traced_call(
        layer_norm_impls,
        _layer_norm_op,
        a.reshape(-1, c),
        weight,
        bias,
        b.reshape(-1, c),
        float(eps),
        bool(rms),
    )
    return out.view(a.shape), h.view(a.shape)


# ------------------------------------------------------------------- rules


def _rewrite_mlps(graph: torch.fx.Graph) -> int:
    """
    Replace ``linear -> act -> linear ...`` chains with ``pno_fused_mlp``.

    Parameters
    ----------
    graph : torch.fx.Graph
        Dynamo graph, edited in place.

    Returns
    -------
    int
        Chains replaced.
    """
    from physicsnemo_ops.ops.fused_mlp import backend_max_layers

    max_layers = backend_max_layers()  # None: no backend, so no limit

    count = 0
    for node in list(graph.nodes):
        first = None if node._erased else _linear_args(node)
        if first is None:
            continue
        x = first[0]
        tx = _meta(x)
        if tx is None or not tx.dtype.is_floating_point:
            continue
        weights, biases = [first[1]], [first[2]]
        act: str | None = None
        last, last_act = node, False
        while True:
            a = _sole_user(last)
            name = _activation(a) if a is not None else None
            if a is None or name is None or (act is not None and name != act):
                break
            nxt = _sole_user(a)
            lin = _linear_args(nxt) if nxt is not None else None
            if lin is None or lin[0] is not a or len(weights) == max_layers:
                if len(weights) >= 2:  # a trailing activation joins the chain
                    last, last_act = a, True
                break
            act = name
            weights.append(lin[1])
            biases.append(lin[2])
            last = nxt
        if len(weights) < 2 or act is None:
            continue
        with graph.inserting_after(last):
            fused = graph.call_function(pno_fused_mlp, (x, weights, biases, act, last_act))
        fused.meta = dict(last.meta)
        last.replace_all_uses_with(fused)
        graph.eliminate_dead_code()
        count += 1
    return count


def _rewrite_epilogues(graph: torch.fx.Graph) -> int:
    """
    Absorb ``* s``, ``+ r`` and ``.to(dtype)`` after a rewritten MLP.

    Parameters
    ----------
    graph : torch.fx.Graph
        Graph, edited in place.

    Returns
    -------
    int
        Terms absorbed.
    """
    count = 0
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target is not pno_fused_mlp:
            continue
        y = _meta(node)
        while True:
            user = _sole_user(node)
            if user is None or y is None:
                break
            kw = dict(node.kwargs)
            other = None
            if user.op == "call_function" and user.target in _MUL and len(user.args) == 2:
                other = user.args[1] if user.args[0] is node else user.args[0]
                if (
                    not isinstance(other, (int, float))
                    or "scale" in kw
                    or "residual" in kw
                    or "out_dtype" in kw
                ):
                    break
                kw["scale"] = float(other)
            elif (
                user.op == "call_function"
                and user.target in _ADD
                and len(user.args) == 2
                and not user.kwargs
            ):
                other = user.args[1] if user.args[0] is node else user.args[0]
                r = _meta(other)
                if (
                    other is node  # y + y: a node cannot be its own residual
                    or r is None
                    or r.shape != y.shape
                    or r.dtype != y.dtype
                    or "residual" in kw
                    or "out_dtype" in kw
                ):
                    break
                kw["residual"] = other
            elif (
                user.op == "call_method"
                and user.target == "to"
                and len(user.args) == 2
                and isinstance(user.args[1], torch.dtype)
                and not user.kwargs
            ):
                if "out_dtype" in kw or "residual" in kw or not user.args[1].is_floating_point:
                    break
                kw["out_dtype"] = user.args[1]
            else:
                break
            # Move the MLP to the term it absorbs: that term's other operand
            # (a residual) may be computed after the MLP. The term is the
            # MLP's only user, so nothing between them reads the MLP.
            user.prepend(node)
            node.kwargs = kw
            node.meta = dict(user.meta)
            user.replace_all_uses_with(node)
            graph.erase_node(user)
            y = _meta(node)
            count += 1
    return count


def _norm_call(node: torch.fx.Node) -> tuple[Any, Any, Any, Any, bool] | None:
    """
    Return ``(input, weight, bias, eps, rms)`` of a last-axis norm call, or None.

    Parameters
    ----------
    node : torch.fx.Node
        Candidate node.

    Returns
    -------
    tuple or None
        The norm's arguments.
    """
    if node.op != "call_function" or node.target not in _NORMS:
        return None
    rms = node.target in (_F.rms_norm, torch.rms_norm)
    names = ("input", "normalized_shape", "weight") + (("eps",) if rms else ("bias", "eps"))
    args = dict(zip(names, node.args, strict=False))
    args.update(node.kwargs)
    x = args.get("input")
    shape = args.get("normalized_shape")
    t = _meta(x)
    if (
        t is None
        or not isinstance(shape, (tuple, list))
        or len(shape) != 1
        or shape[0] != t.shape[-1]
    ):
        return None
    eps = args.get("eps")
    if eps is None:
        eps = torch.finfo(t.dtype).eps if rms else 1e-5
    # A Node under dynamic=True (module floats become symbolic): passed through.
    return x, args.get("weight"), args.get("bias"), eps, rms


def _rewrite_residual_norms(graph: torch.fx.Graph) -> int:
    """
    Replace ``norm(a + b)`` with the fused residual norm.

    Parameters
    ----------
    graph : torch.fx.Graph
        Graph, edited in place.

    Returns
    -------
    int
        Norms replaced.
    """
    count = 0
    for node in list(graph.nodes):
        call = _norm_call(node)
        if call is None:
            continue
        h, weight, bias, eps, rms = call
        if not (isinstance(h, torch.fx.Node) and h.op == "call_function" and h.target in _ADD):
            continue
        if len(h.args) != 2 or h.kwargs:
            continue
        a, b = h.args
        ta, tb, th = _meta(a), _meta(b), _meta(h)
        if ta is None or tb is None or th is None:
            continue
        if not (ta.shape == tb.shape == th.shape and ta.dtype == tb.dtype == th.dtype):
            continue
        if not th.dtype.is_floating_point:
            continue
        for p in (weight, bias):
            tp = _meta(p)
            if p is not None and (tp is None or tp.dtype != th.dtype):
                break
        else:
            # The fused node also yields the sum, so it must come before every
            # other user of the sum: put it where the sum is. If a parameter
            # (weight, bias or a traced eps) is computed after the sum, it can
            # only go at the norm, which is right when the sum has no earlier
            # user.
            order = {n: i for i, n in enumerate(graph.nodes)}
            params = [p for p in (weight, bias, eps) if isinstance(p, torch.fx.Node)]
            if all(order[p] < order[h] for p in params):
                anchor = h
            elif all(order[u] > order[node] for u in h.users if u is not node):
                anchor = node
            else:
                continue
            with graph.inserting_before(anchor):
                fused = graph.call_function(pno_residual_norm, (a, b, weight, bias, eps, rms))
                out = graph.call_function(operator.getitem, (fused, 0))
                h_new = graph.call_function(operator.getitem, (fused, 1))
            out.meta = dict(node.meta)
            h_new.meta = dict(h.meta)
            node.replace_all_uses_with(out)
            graph.erase_node(node)
            h.replace_all_uses_with(h_new)
            graph.erase_node(h)
            count += 1
    return count


_RULE_FNS: dict[str, Callable[[torch.fx.Graph], int]] = {
    "fused_mlp": _rewrite_mlps,
    "epilogue": _rewrite_epilogues,
    "residual_norm": _rewrite_residual_norms,
}


def rewrite(gm: torch.fx.GraphModule, rules: Sequence[str] = RULES) -> dict[str, int]:
    """
    Rewrite a Dynamo graph onto physicsnemo-ops, in place.

    Parameters
    ----------
    gm : torch.fx.GraphModule
        The graph Dynamo hands a backend.
    rules : Sequence[str], optional
        Rules to apply (default: all of ``RULES``).

    Returns
    -------
    dict
        How many times each rule fired.

    Raises
    ------
    ValueError
        On an unknown rule name.
    """
    unknown = set(rules) - set(RULES)
    if unknown:
        raise ValueError(f"unknown rewrite rules {sorted(unknown)}; known: {RULES}")
    counts = {name: _RULE_FNS[name](gm.graph) for name in RULES if name in rules}
    if any(counts.values()):
        gm.graph.lint()
        gm.recompile()
    return counts


def make_backend(
    rules: Sequence[str] = RULES,
    inner: Callable[..., Any] | None = None,
) -> Callable[..., Any]:
    """
    Build a ``torch.compile`` backend that rewrites, then compiles.

    Parameters
    ----------
    rules : Sequence[str], optional
        Rewrite rules (default: all).
    inner : Callable or None, optional
        The backend that compiles the rewritten graph (default: Inductor).

    Returns
    -------
    Callable
        ``backend(gm, example_inputs)``.
    """

    def compile_rewritten(gm: torch.fx.GraphModule, example_inputs: list[Any]) -> Any:
        """
        Rewrite ``gm``, then compile it with the inner backend.

        Parameters
        ----------
        gm : torch.fx.GraphModule
            Dynamo graph.
        example_inputs : list
            Example inputs.

        Returns
        -------
        Callable
            The compiled graph.
        """
        rewrite(gm, rules)
        if inner is not None:
            return inner(gm, example_inputs)
        from torch._inductor.compile_fx import compile_fx

        return compile_fx(gm, example_inputs)

    return compile_rewritten


#: The default backend: every rule, then Inductor.
backend = make_backend()

# A re-import (or another package) may own the name already.
with contextlib.suppress(Exception):
    from torch._dynamo import register_backend

    register_backend(name="physicsnemo")(backend)
