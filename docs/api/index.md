# PhysicsNeMo Ops API Reference

Public APIs of PhysicsNeMo Ops, generated directly from the source docstrings.

Each framework frontend exposes the same set of operations under a shared contract:

- **PyTorch**: `physicsnemo_ops.torch` (autograd, `torch.compile`, `vmap`)
- **JAX**: `physicsnemo_ops.jax` (`jit`, `grad`, `vmap`, XLA FFI)
- **CuPy / DLPack**: `physicsnemo_ops.cuda` (zero-copy, non-differentiable)

## Top-Level Controls

::: physicsnemo_ops.use_deterministic_algorithms

::: physicsnemo_ops.are_deterministic_algorithms_enabled
