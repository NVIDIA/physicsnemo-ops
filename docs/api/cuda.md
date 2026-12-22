# CUDA / CuPy Frontend (`physicsnemo_ops.cuda`)

Zero-copy, non-differentiable operations over CuPy arrays and any object exposing
`__cuda_array_interface__` or `__dlpack__`.

## Scatter and Segment Reductions

::: physicsnemo_ops.cuda.scatter

::: physicsnemo_ops.cuda.index_plan

::: physicsnemo_ops.cuda.gather_rows

::: physicsnemo_ops.cuda.segment_csr

::: physicsnemo_ops.cuda.gather_csr

## Row Utilities

::: physicsnemo_ops.cuda.unique_rows

::: physicsnemo_ops.cuda.lookup_rows

## Spatial Neighbors

::: physicsnemo_ops.cuda.knn

::: physicsnemo_ops.cuda.radius_search

## Attention and Slice Attention

::: physicsnemo_ops.cuda.attn_sdpa

::: physicsnemo_ops.cuda.attn_lse_reduce

::: physicsnemo_ops.cuda.attn_apply

::: physicsnemo_ops.cuda.slice_attn_softmax_reduce

::: physicsnemo_ops.cuda.slice_attn_flash_encode

### Reference Attention Compositions

::: physicsnemo_ops.cuda.attention.physics_attention.slice_attention

::: physicsnemo_ops.cuda.attention.flare_attention.flare_attention

## Layers and Epilogues

::: physicsnemo_ops.cuda.fused_mlp

::: physicsnemo_ops.cuda.layer_norm

::: physicsnemo_ops.cuda.rms_norm

::: physicsnemo_ops.cuda.epilogue

## Geometry (Signed Distance Fields)

::: physicsnemo_ops.cuda.sdf_build

::: physicsnemo_ops.cuda.sdf_query

::: physicsnemo_ops.cuda.signed_distance_field
