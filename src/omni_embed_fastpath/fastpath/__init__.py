"""Building blocks for the `fast` pipeline variant (src/omni_embed_fastpath/pipelines/optimized_fast.py).

- `vit_attention`: grouped window attention for the Qwen2.5-Omni vision encoder (sdpa/eager backends).
- `prefetch`: CPU decode + preprocess workers that run ahead of the GPU.
"""
