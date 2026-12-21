# PyTorch Frontend (`physicsnemo_ops.torch`)

Differentiable, `torch.compile`- and `vmap`-compatible operations for PyTorch (`>= 2.13`).

## Scatter and Segment Reductions

::: physicsnemo_ops.torch.scatter

::: physicsnemo_ops.torch.index_plan

::: physicsnemo_ops.torch.IndexPlan

::: physicsnemo_ops.torch.gather_rows

::: physicsnemo_ops.torch.segment_csr

::: physicsnemo_ops.torch.gather_csr

## Row Utilities

::: physicsnemo_ops.torch.unique_rows

::: physicsnemo_ops.torch.lookup_rows

## Spatial Neighbors

::: physicsnemo_ops.torch.knn

::: physicsnemo_ops.torch.radius_search

::: physicsnemo_ops.torch.radius_search_csr

## Attention and Slice Attention

::: physicsnemo_ops.torch.attn_sdpa

::: physicsnemo_ops.torch.attn_lse_reduce

::: physicsnemo_ops.torch.attn_apply

::: physicsnemo_ops.torch.slice_attn_softmax_reduce

::: physicsnemo_ops.torch.slice_attn_flash_encode

### Reference Attention Compositions

::: physicsnemo_ops.torch.attention.physics_attention.slice_attention

::: physicsnemo_ops.torch.attention.flare_attention.flare_attention

## Layers and Epilogues

::: physicsnemo_ops.torch.fused_mlp

::: physicsnemo_ops.torch.layer_norm

::: physicsnemo_ops.torch.rms_norm

::: physicsnemo_ops.torch.epilogue

## Geometry (Signed Distance Fields)

::: physicsnemo_ops.torch.sdf_build

::: physicsnemo_ops.torch.SdfStructure

::: physicsnemo_ops.torch.sdf_query

::: physicsnemo_ops.torch.signed_distance_field
