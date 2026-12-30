# Config fields

Source: [`data/sources/config.json`](../data/sources/config.json), flattened in [`data/config_fields.csv`](../data/config_fields.csv). Comparison configs are in [`data/sources/compare/`](../data/sources/compare/). Diff counts are in [`data/config_diff.json`](../data/config_diff.json).

The 1214, 1017, and September V4.1 Flash `config.json` files are byte-identical.

`generation_config.json`, `preprocessor_config.json`, and `processor_config.json` are absent from the Hugging Face repo (HTTP 404 at fetch). Sampling defaults on the model card are `temperature=1.0`, `top_p=1.0`, context 1M, `max_tokens >= 256K`.

## Top level

| Field | Value | Role |
| --- | --- | --- |
| `architectures` | `DeepseekV41ForCausalLM` | Transformers class name |
| `model_type` | `deepseek_v41` | Model family id |
| `dtype` | `bfloat16` | Declared default dtype. The shipped checkpoint is mixed FP8/MXFP4, not a BF16 weight dump |
| `transformers_version` | `5.6.0` | Version recorded when the config was written |
| `bos_token_id` | 0 | `<｜begin▁of▁sentence｜>` |
| `eos_token_id` | 1 | `<｜end▁of▁sentence｜>` |
| `pad_token_id` | 2 | `<｜▁pad▁｜>` |
| `image_token_id` | 129264 | `<｜deepseek_image｜>` |

## Quantization

| Field | Value | Role |
| --- | --- | --- |
| `quant_method` | `fp8` | Hub quantization label |
| `activation_scheme` | `dynamic` | Activations quantized at runtime |
| `weight_block_size` | `[32, 32]` | FP8 dense-weight block. V3/V3.2 used `[128, 128]` |
| `scale_fmt` | `ue8m0` | Power-of-two scale format |
| `expert_dtype` | `fp4` | Routed expert weights |

Header measurement: routed expert `.weight` tensors are stored as `I8` with shape whose last dimension is half the logical K dimension. [`inference/convert.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/inference/convert.py) unpacks two E2M1 values per byte. Shared experts and attention weights are `F8_E4M3`.

## Text backbone

| Field | Value | Role |
| --- | --- | --- |
| `vocab_size` | 129280 | Matches tokenizer id space |
| `hidden_size` | 5120 | Residual width |
| `moe_intermediate_size` | 2304 | SwiGLU intermediate width per expert |
| `num_hidden_layers` | 40 | Backbone depth. Paper: 20 encoder + 20 decoder |
| `num_attention_heads` | 64 | Query heads |
| `num_key_value_heads` | 1 | One shared KV latent per layer |
| `head_dim` | 512 | Latent KV width |
| `qk_rope_head_dim` | 64 | RoPE tail on the 512-d latent |
| `q_lora_rank` | 1280 | Query low-rank bottleneck |
| `o_lora_rank` | 1024 | Output low-rank width per group |
| `o_groups` | 8 | Grouped output projection |
| `hidden_act` | `silu` | SwiGLU activation |
| `swiglu_limit` | 10.0 | Clamp used by the reference expert kernel |
| `rms_norm_eps` | `1e-20` | RMSNorm epsilon. V3 used `1e-6` |
| `attention_bias` | false | No attention bias |
| `attention_dropout` | 0.0 | Inference config |
| `initializer_range` | 0.02 | Training initializer, unused at inference |
| `use_cache` | true | KV cache enabled |
| `tie_word_embeddings` | false | `embed.weight` and `head.weight` are separate BF16 tensors |
| `max_position_embeddings` | 1048576 | 1M context |
| `rope_theta` | 10000 | Base RoPE theta for SWA layers |
| `rope_scaling.rope_type` | `yarn` | YaRN |
| `rope_scaling.factor` | 16 | YaRN factor |
| `rope_scaling.beta_fast` | 32 | YaRN band |
| `rope_scaling.beta_slow` | 1 | YaRN band |
| `rope_scaling.original_max_position_embeddings` | 65536 | Pre-extension context |

## MoE

| Field | Value | Role |
| --- | --- | --- |
| `n_routed_experts` | 384 | Routed experts per backbone layer |
| `n_shared_experts` | 1 | Shared expert, always on |
| `num_experts_per_tok` | 6 | Routed experts per token |
| `scoring_func` | `sqrtsoftplus` | `sqrt(softplus(score))` in `inference/model.py` |
| `topk_method` | `noaux_tc` | Selection uses score plus correction bias |
| `norm_topk_prob` | true | Renormalize the six routing weights |
| `routed_scaling_factor` | 1.5 | Scale applied after renormalization |

V3/V3.2 used 256 experts, top-8, sigmoid scores, `n_group=8`, `topk_group=4`. Those group fields are absent here.

## Attention compression and sharing

| Field | Value | Role |
| --- | --- | --- |
| `sliding_window` | 128 | Per-layer SWA window |
| `compress_ratios` | 43 entries: layers 0-1 = 0, 2-19 = 2, 20-39 = 1, 40-42 = 0 | 0 means SWA only. The last three entries are DSpark layers |
| `compress_rope_theta` | 160000 | RoPE theta for compressed positions |
| `kv_source_layer_ids` | `[2, 8, 14, 20]` | Layers that own compressed main KV and indexer K |
| `index_source_layer_ids` | `[2, 8, 14, 20, 24, 28, 32, 36]` | Layers that run an indexer |
| `index_n_heads` | 32 | Indexer query heads |
| `index_head_dim` | 128 | Indexer key width |
| `index_topk` | 512 | Compressed positions kept per query |
| `candidate_source_layer_id` | 20 | Hierarchical candidate source |
| `candidate_topk_blocks` | 2048 | Candidate blocks |
| `candidate_block_size` | 8 | Positions per candidate block |

## mHC, Engram, DSpark

| Field | Value | Role |
| --- | --- | --- |
| `hc_mult` | 4 | Parallel residual streams |
| `hc_sinkhorn_iters` | 20 | Sinkhorn iterations on the combine matrix |
| `hc_eps` | `1e-6` | Sinkhorn epsilon |
| `engram_layer_ids` | `[1, 14]` | Engram insertion layers |
| `engram_num_embeddings` | `[384006168, 384016682]` | Table rows. Measured shapes match |
| `engram_max_ngram_size` | 4 | 2-, 3-, and 4-grams |
| `engram_vocab_size` | 16000000 | Prime search start for hash buckets |
| `engram_n_heads` | 8 | Hash heads |
| `engram_head_dim` | 256 | Row width |
| `engram_pad_token_id` | 2 | Pad id used when an n-gram has no history |
| `engram_compressed_vocab_size` | 99092 | Compressed tokenizer size used by the hash |
| `num_nextn_predict_layers` | 3 | DSpark stages |
| `dspark_block_size` | 5 | Draft block length |
| `dspark_noise_token_id` | 128799 | Measured token string is `<｜System｜>` |
| `dspark_target_layer_ids` | `[37, 38, 39]` | Backbone layers whose attention inputs feed the draft head |
| `dspark_markov_rank` | 256 | Markov head width |
| `dspark_n_routed_experts` | 128 | Experts in each DSpark MoE |
| `dspark_num_experts_per_tok` | 3 | DSpark top-k |

## Vision

| Field | Value | Role |
| --- | --- | --- |
| `num_hidden_layers` | 32 | DeepSeek-ViT depth |
| `hidden_size` | 1024 | ViT width |
| `num_attention_heads` | 16 | ViT heads |
| `intermediate_size` | 2816 | ViT SwiGLU width |
| `patch_size` | 14 | Patch size. Measured `vision.patch_embed.proj.weight` is `[1024, 588]` = `1024 x (3*14*14)` |
| `rope_theta` | 10000 | 2D RoPE |
| `downsample_ratio` | 3 | 3x3 pixel unshuffle |
| `max_image_tokens` | 1024 | Cap after downsample |
| `min_pixels` | 295936 | Minimum pixels |
| `max_wh_ratio` | null | No configured aspect-ratio cap |

## Diff versus V3, V3.2, and V4

[`data/config_diff.json`](../data/config_diff.json) records 129 field diffs against V3, 128 against V3.2, and 129 against V4-Flash. The architectures are not a small edit of V3.

Lineage points that the configs do show:

- V3: 61 layers, hidden 7168, MLA with `kv_lora_rank=512`, 256 experts, top-8, 1 MTP layer, dense first 3 layers (`first_k_dense_replace=3`).
- V3.2: same backbone as V3 plus indexer fields `index_n_heads=64`, `index_topk=2048`.
- V4-Flash: 43 layers, hidden 4096, 256 experts, top-6, mHC, compression ratios 4 and 128, 1 next-n layer, `num_hash_layers=3`.
- V4.1 Flash 1214: 40 layers, hidden 5120, 384 experts, top-6, Engram, DSpark with 3 stages, compression ratios 1 and 2, vision tower.

V4 introduced mHC and hybrid compressed attention. V4.1 keeps those families and changes the compression schedule, adds Engram, and replaces the single MTP layer with DSpark.
