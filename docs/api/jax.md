# JAX Frontend (`physicsnemo_ops.jax`)

`jit`-, `grad`-, and `vmap`-compatible operations for JAX (`>= 0.11`), dispatching to XLA FFI
custom calls when the compiled backend is active.

## Scatter and Segment Reductions

::: physicsnemo_ops.jax.scatter

::: physicsnemo_ops.jax.index_plan

::: physicsnemo_ops.jax.gather_rows

::: physicsnemo_ops.jax.segment_csr

::: physicsnemo_ops.jax.gather_csr

## Row Utilities

::: physicsnemo_ops.jax.unique_rows

::: physicsnemo_ops.jax.lookup_rows

## Spatial Neighbors

::: physicsnemo_ops.jax.knn

::: physicsnemo_ops.jax.radius_search

## Attention and Slice Attention

::: physicsnemo_ops.jax.attn_sdpa

::: physicsnemo_ops.jax.attn_lse_reduce

::: physicsnemo_ops.jax.attn_apply

::: physicsnemo_ops.jax.slice_attn_softmax_reduce

::: physicsnemo_ops.jax.slice_attn_flash_encode

### Reference Attention Compositions

::: physicsnemo_ops.jax.attention.physics_attention.slice_attention

::: physicsnemo_ops.jax.attention.flare_attention.flare_attention

## Layers and Epilogues

::: physicsnemo_ops.jax.fused_mlp

::: physicsnemo_ops.jax.layer_norm

::: physicsnemo_ops.jax.rms_norm

::: physicsnemo_ops.jax.epilogue

## Geometry (Signed Distance Fields)

::: physicsnemo_ops.jax.sdf_build

::: physicsnemo_ops.jax.sdf_query

::: physicsnemo_ops.jax.signed_distance_field
