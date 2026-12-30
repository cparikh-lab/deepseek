# 01. Lineage

Dates below are taken from the DeepSeek API changelog, Hugging Face repository timestamps, or the paper submission date. When those sources disagree by a day, both dates are listed.

Parameter counts are the figures published by DeepSeek. Hugging Face `safetensors.total` is a storage count of the released checkpoint and is not the same quantity.

## Timeline

| Date | Event | Primary source |
| --- | --- | --- |
| 2024-01-11 | DeepSeekMoE paper submitted | [arXiv:2401.06066](https://arxiv.org/abs/2401.06066) |
| 2024-05-07 | DeepSeek-V2 paper submitted | [arXiv:2405.04434](https://arxiv.org/abs/2405.04434) |
| 2024-05-17 | API `deepseek-chat` upgraded to DeepSeek-V2-0517 | [API changelog](https://api-docs.deepseek.com/updates/) |
| 2024-08-28 | Auxiliary-loss-free load balancing paper submitted | [arXiv:2408.15664](https://arxiv.org/abs/2408.15664) |
| 2024-12-25 | Hugging Face `DeepSeek-V3` repository created | [HF API](https://huggingface.co/api/models/deepseek-ai/DeepSeek-V3) |
| 2024-12-26 | API `deepseek-chat` upgraded to DeepSeek-V3 | [API changelog](https://api-docs.deepseek.com/updates/) |
| 2024-12-27 | DeepSeek-V3 paper submitted | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) |
| 2025-01-20 | DeepSeek-R1 released; API `deepseek-reasoner` | [API changelog](https://api-docs.deepseek.com/updates/), [HF `DeepSeek-R1`](https://huggingface.co/deepseek-ai/DeepSeek-R1) |
| 2025-01-22 | DeepSeek-R1 paper first submitted | [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) |
| 2025-02-24 onward | Open Source Week: FlashMLA, DeepEP, DeepGEMM, DualPipe, EPLB, 3FS | [open-infra-index](https://github.com/deepseek-ai/open-infra-index) |
| 2025-09-29 | DeepSeek-V3.2-Exp; API upgraded | [API changelog](https://api-docs.deepseek.com/updates/) |
| 2025-12-01 | DeepSeek-V3.2; API `deepseek-chat` / `deepseek-reasoner` upgraded | [API changelog](https://api-docs.deepseek.com/updates/) |
| 2025-12-02 | DeepSeek-V3.2 paper submitted | [arXiv:2512.02556](https://arxiv.org/abs/2512.02556) |
| 2026-04-22 | Hugging Face `DeepSeek-V4-Flash` and `DeepSeek-V4-Pro` created | HF API |
| 2026-04-24 | DeepSeek-V4 preview on the API | [API changelog](https://api-docs.deepseek.com/updates/), [V4 preview note](https://www.deepseek.com/en/news/v4-preview/) |
| 2026-04-26 | DeepSeek-V4 paper submitted | [arXiv:2606.19348](https://arxiv.org/abs/2606.19348) |
| 2026-07-31 | DeepSeek-V4-Flash API update | [API changelog](https://api-docs.deepseek.com/updates/) |
| 2026-08-13 | DeepSeek-V4-Pro GA update; current pricing page lists `DeepSeek-V4-Pro-0813` | [API changelog](https://api-docs.deepseek.com/updates/), [pricing](https://api-docs.deepseek.com/quick_start/pricing/) |
| 2026-09-10 | DeepSeek-V4.1-Flash released | [API changelog](https://api-docs.deepseek.com/updates/), [HF](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) |
| 2026-09-17 | DeepSeek-V4.1-Flash paper submitted | [arXiv:2609.19969](https://arxiv.org/abs/2609.19969) |
| 2026-10-17 | DeepSeek-V4.1-Flash-1017 | [API changelog](https://api-docs.deepseek.com/updates/) |
| 2026-12-14 | DeepSeek-V4.1-Flash-1214; API model `deepseek-flash` | [API changelog](https://api-docs.deepseek.com/updates/), [pricing](https://api-docs.deepseek.com/quick_start/pricing/) |

The Hugging Face `DeepSeek-V2` repository timestamp is 2024-04-22, earlier than the paper. This note dates the public V2 architecture to the paper and the API changelog, not to that repository creation time.

## V2: MLA and DeepSeekMoE

DeepSeek-V2 is a 236B-parameter MoE with 21B parameters activated per token, 128K context, trained on 8.1T tokens ([DeepSeek-V2, arXiv:2405.04434](https://arxiv.org/abs/2405.04434)). Relative to DeepSeek 67B, the paper reports 42.5% lower training cost, a 93.3% KV cache reduction, and 5.76 times maximum generation throughput.

Architecture, from the paper and the released config:

- 60 layers, hidden size 5120, 128 heads ([V2 config](https://huggingface.co/deepseek-ai/DeepSeek-V2/raw/main/config.json)).
- MLA with `kv_lora_rank` 512, `q_lora_rank` 1536, `qk_rope_head_dim` 64.
- DeepSeekMoE: 2 shared experts, 160 routed experts, 6 routed experts per token, expert intermediate size 1536. The first layer stays dense (`first_k_dense_replace`: 1).
- Routing uses softmax affinities and `group_limited_greedy` with auxiliary loss (`aux_loss_alpha`: 0.001).

V2 is the model that made KV cache size a first-class DeepSeek design constraint.

## V3: scale, aux-loss-free routing, MTP, FP8

DeepSeek-V3 is a 671B-parameter MoE with 37B activated per token, pretrained on 14.8T tokens ([DeepSeek-V3, arXiv:2412.19437](https://arxiv.org/abs/2412.19437)). It keeps MLA and DeepSeekMoE from V2 and adds:

- Auxiliary-loss-free load balancing, with a complementary sequence-wise balance loss.
- Multi-token prediction with depth \(D=1\).
- FP8 mixed-precision training.
- DualPipe pipeline parallelism.

Config deltas versus V2 ([V3 config](https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json)): 61 layers, hidden size 7168, 1 shared expert, 256 routed experts, 8 experts per token, sigmoid scoring, `topk_method` `noaux_tc`, first three layers dense, `num_nextn_predict_layers` 1.

The paper reports 2.788M H800 GPU hours for the official training run. Cost caveats are in [05-training-efficiency.md](05-training-efficiency.md).

## R1: reasoning via RL on the V3 base

DeepSeek-R1 is not a new backbone. The released `config.json` is a DeepSeek-V3 config ([R1 config](https://huggingface.co/deepseek-ai/DeepSeek-R1/raw/main/config.json)). The paper trains DeepSeek-R1-Zero from DeepSeek-V3-Base with GRPO and rule-based rewards, then builds DeepSeek-R1 with cold-start SFT, RL, rejection sampling, and a second RL stage ([DeepSeek-R1, arXiv:2501.12948](https://arxiv.org/abs/2501.12948)). Distilled Qwen and Llama students are separate dense models. See [06-reasoning-rl.md](06-reasoning-rl.md).

The V3 report says V3 post-training distilled reasoning capability from the R1 series ([DeepSeek-V3, arXiv:2412.19437](https://arxiv.org/abs/2412.19437)).

## V3.2: sparse attention on the V3.1-Terminus base

DeepSeek-V3.2 keeps the V3-family MoE shape and changes attention. The paper says the only architectural modification versus DeepSeek-V3.1-Terminus is DeepSeek Sparse Attention (DSA), introduced by continued training ([DeepSeek-V3.2, arXiv:2512.02556](https://arxiv.org/abs/2512.02556)). DSA uses a lightning indexer and top-k token selection, instantiated in MLA's MQA mode, with \(k=2048\).

The V3.2 config still shows the V3 MLA ranks and 256 routed experts, and adds indexer fields: `index_n_heads` 64, `index_head_dim` 128, `index_topk` 2048 ([V3.2 config](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/raw/main/config.json)). Context in that config remains 163840, matching the 128K extension described in the paper.

V3.2-Exp (2025-09-29) is the experimental predecessor named in the paper. V3.2-Speciale is a high-compute reasoning variant served on a temporary endpoint through 2025-12-15 ([API changelog](https://api-docs.deepseek.com/updates/)).

## V4 preview: million-token context, CSA and HCA

The V4 preview announcement is dated 2026-04-24 ([DeepSeek news](https://www.deepseek.com/en/news/v4-preview/)). The paper presents two MoE models, both with 1M-token context ([DeepSeek-V4, arXiv:2606.19348](https://arxiv.org/abs/2606.19348)):

- DeepSeek-V4-Pro: 1.6T total parameters, 49B activated.
- DeepSeek-V4-Flash: 284B total parameters, 13B activated.

What changed versus V3:

- Hybrid attention: Compressed Sparse Attention (CSA) plus Heavily Compressed Attention (HCA). CSA compresses KV along the sequence, then applies DSA. HCA compresses more aggressively and keeps dense attention over the compressed entries.
- Manifold-Constrained Hyper-Connections (mHC) replace ordinary residual connections.
- Muon optimizer for most modules.
- DeepSeekMoE retained, with affinity scores from \(\operatorname{Sqrt}(\operatorname{Softplus}(\cdot))\) instead of sigmoid, and hash routing on the initial MoE layers.
- MTP configuration "identical to that of DeepSeek-V3".
- Routed expert weights in FP4. Post-training uses FP4 quantization-aware training for expert weights and the indexer QK path. The paper names the format MXFP4.

At 1M context, the paper reports that V4-Pro uses 27% of V3.2 single-token inference FLOPs and 10% of V3.2 KV cache; V4-Flash uses 10% of the FLOPs and 7% of the KV cache.

V4-Flash config, for comparison with V4.1 ([V4-Flash config](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/main/config.json)): 43 layers, hidden size 4096, 256 routed experts, 6 experts per token, `index_topk` 512, `sliding_window` 128, `num_nextn_predict_layers` 1, expert dtype FP4, FP8 weights with 128 by 128 blocks.

The V4 paper does not report GPU hours or a dollar training cost. That gap is stated again in the training note.

## V4.1 Flash: CED, CSA2, Engram, DSpark

Released 2026-09-10 ([API changelog](https://api-docs.deepseek.com/updates/)). The technical report is [arXiv:2609.19969](https://arxiv.org/abs/2609.19969). Current API id `deepseek-flash` is served by DeepSeek-V4.1-Flash-1214 as of the pricing page fetched for these notes ([pricing](https://api-docs.deepseek.com/quick_start/pricing/)).

Published architecture numbers:

- 552B backbone parameters and 196B Engram parameters.
- 8B activated per token in prefill, 16B in decode.
- 40 layers: 20-layer causal encoder, 20-layer decoder.
- Native image and text input, 1M context.
- Pretrained on 45T multimodal tokens.

What changed versus V4:

- Causal Encoder-Decoder (CED): decoder global KV is projected from the last encoder hidden state, so most prompt tokens skip a full decoder pass.
- CSA2 replaces the CSA / HCA hybrid. Layers are statically Full, Reindex, or Reuse, sharing main KV and indexer K across layers.
- Hierarchical Sparse Indexer in the decoder.
- FP4 main KV cache. Global KV footprint 890 bytes per token.
- SWA Bounded Replay for persistent cache.
- MTP omitted during backbone pretraining; DSpark speculative decoding trained separately.
- Single-Pass mHC.

The 1017 and 1214 releases are later checkpoints of the same family. The 1214 model card describes an upgrade over V4.1-Flash and V4.1-Flash-1017, with parallel tool calling as a latency change ([HF card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)). The 1214 `config.json` matches the original V4.1 Flash config on the architecture fields checked for these notes.

### Parameter-count discrepancy, stated explicitly

The V4.1 Flash paper and model card report 552B backbone parameters plus 196B Engram parameters, and 8B / 16B activated parameters ([arXiv:2609.19969](https://arxiv.org/abs/2609.19969), [HF card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)). Hugging Face also displays "Model size 763B params". The Hub API reports `safetensors.total` 763205315794 for both `DeepSeek-V4.1-Flash` and `DeepSeek-V4.1-Flash-1214`, with a large `I8` bucket consistent with packed FP4 expert weights. DeepSeek has not published a reconciliation of 552B + 196B = 748B against the 763B Hub count. These notes treat 552B / 196B / 8B / 16B as the paper's architectural counts, and 763B as the Hub storage count. They are not interchangeable.

## What to read next

[02-moe.md](02-moe.md) for expert routing. [03-mla.md](03-mla.md) for the cache math that V2 started and V4.1 continued by other means.
