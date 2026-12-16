# Tensor Mapping (`WePocketModel1.0-2B-GGUF`)

## 1. `language-Q4_K_M.gguf` (320 tensors, 1.88B params)
- `token_embd.weight` (`[2048, 248320]` in ggml, `Q4_K` / `Q6_K`): Shared input embedding table & tied `lm_head`. Rows are dequantized on demand via `GgufTensorStore::read_rows_f32` for `wepm_eval` embedding inputs.
- `blk.{0..23}.*`: 24 hybrid layers (`linear_attention` Gated DeltaNet + `full_attention` every 4th layer). Executed natively by `llama.cpp` (`37b0f9c36ae910c5a445b3934e840084ebc9b132`).

## 2. `multimodal-BF16.gguf` (336 tensors, 351M params, BF16)
- **Vision Patch & Pos Embed:**
  - `model.visual.patch_embed.proj.weight` (`[1536, 1024]` ggml -> `[1024, 1536]` row-major) + `.bias` (`[1024]`)
  - `model.visual.pos_embed.weight` (`[1024, 2304]` ggml -> `[2304, 1024]` row-major, 48x48 grid)
- **Vision Transformer Blocks (`model.visual.blocks.{0..23}.*`):**
  - `norm1.{weight,bias}` (`[1024]`)
  - `attn.qkv.{weight,bias}` (`[1024, 3072]`, `[3072]`)
  - `attn.proj.{weight,bias}` (`[1024, 1024]`, `[1024]`)
  - `norm2.{weight,bias}` (`[1024]`)
  - `mlp.linear_fc1.{weight,bias}` (`[1024, 4096]`, `[4096]`)
  - `mlp.linear_fc2.{weight,bias}` (`[4096, 1024]`, `[1024]`)
- **Spatial Merger (`model.visual.merger.*`):**
  - `norm.{weight,bias}` (`[1024]`, pre-shuffle LayerNorm)
  - `linear_fc1.{weight,bias}` (`[4096, 4096]`, `[4096]`)
  - `linear_fc2.{weight,bias}` (`[4096, 2048]`, `[2048]`)
- **MGVB (`unimodel.mgvb.*`):**
  - `input_norm.weight` (`[2048]`), `input_proj.weight` (`[2048, 512]`), `query_proj.weight` (`[4096, 512]`), `null_query` (`[512]`)
  - `global_queries` (`[512, 8]`), `global_key.weight`, `global_value.weight`, `global_query_condition.weight`, `global_residual.*`
  - `region_{value,query,position,score,residual}.*`
  - `fine_{value,query,position,score,residual}.*`
  - `granularity_embedding.weight` (`[2048, 3]`), `output_position.weight` (`[4, 2048]`)
- **Task Slots & Heads:**
  - `unimodel.slot_pooler.embedding_slot` (`[2048]`)
  - `unimodel.slot_pooler.decision_slot` (`[2048]`)
  - `unimodel.embedding_head.weight` (`[2048, 2048]`)
  - `unimodel.decision_head.output.weight` (`[2048, 256]`)
