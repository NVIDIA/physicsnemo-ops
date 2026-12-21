# physicsnemo-ops

Operations for physics-ML workloads, callable from PyTorch, JAX and CuPy (or
anything that speaks `__cuda_array_interface__` / DLPack).

```python
from physicsnemo_ops.torch import scatter  # differentiable, torch.compile / vmap
from physicsnemo_ops.jax import scatter  # jit / grad / vmap
from physicsnemo_ops.cuda import scatter  # CuPy and other CAI / DLPack arrays
```

`physicsnemo-ops` is pure Python. Every op has an implementation in plain
framework code. When the optional `physicsnemo-ops-backend` package of highly accelerated, CUDA compiled
kernels is installed (coming soon!), ops dispatch to it instead; the backend decides how each
call runs.

## Install

```bash
# or [jax], [cupy]:
pip install "physicsnemo-ops[torch] @ git+https://github.com/NVIDIA/physicsnemo-ops.git"
# or, with uv:
uv add "physicsnemo-ops[torch] @ git+https://github.com/NVIDIA/physicsnemo-ops.git"
```

Requires Python >= 3.12; CUDA 13 for GPU use. Without the backend, the generic
frontend (`physicsnemo_ops.cuda`) runs its ops through the torch frontend over
DLPack, so it needs PyTorch.

`PNO_IMPL` selects implementations: `PNO_IMPL=-backend` ignores an installed
backend, and `PNO_IMPL=knn=native` forces one op.

Ops use their fastest algorithm by default.
`physicsnemo_ops.use_deterministic_algorithms(True)` (or `PNO_DETERMINISTIC=1`)
selects bitwise-reproducible ones instead; the torch frontend also honours
`torch.use_deterministic_algorithms`.

## Ops

- Scatter and segment reductions, with the `torch_scatter` signatures:
  `scatter(values, index, num_rows, reduce=...)` for an unsorted index and
  `segment_csr(values, offsets, reduce=...)` / `gather_csr` for sorted rows.
- Row utilities: `gather_rows`, `index_plan`, `unique_rows`, `lookup_rows`.
- Neighbors: `knn`, `radius_search`, `radius_search_csr`.
- Sampling: `farthest_point_sampling`.
- Attention: `attn_sdpa`, `attn_lse_reduce`, `attn_apply`, and the slice
  attention ops `slice_attn_*`.
- Layers: `fused_mlp`, `layer_norm`, `rms_norm`, `epilogue`.
- Geometry: `sdf_build`, `sdf_query`, `signed_distance_field`.

Each function's docstring states its contract (shapes, dtypes, gradients).

## Develop

```bash
git clone https://github.com/NVIDIA/physicsnemo-ops.git && cd physicsnemo-ops
uv sync            # creates .venv; nothing compiles
uv run pytest -m "not slow"
```

Issues are welcome.

This project is currently not accepting contributions.

## License

Apache-2.0; see `LICENSE`.
