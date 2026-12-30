# 07. Serving and inference

Training papers describe a model. Serving papers and READMEs describe a machine. This note is the machine: prefill versus decode, expert parallelism, disaggregation, context caching, DeepSeek's open infra repos, and realistic self-hosting tiers.

## Prefill and decode

Prefill consumes the prompt and writes KV state. Decode reads that state and emits one token at a time. The two phases want different hardware schedules.

V3's published deployment ([DeepSeek-V3, arXiv:2412.19437](https://arxiv.org/abs/2412.19437), Section 3.4):

**Prefill minimum unit:** 4 nodes, 32 GPUs.

- Attention: TP4 with sequence parallelism, plus DP8.
- MoE: EP32.
- 32 redundant experts in the prefill stage. Each GPU holds its original 8 experts plus one redundant expert.
- Two micro-batches in flight, overlapping attention and MoE of one with dispatch and combine of the other.

**Decode minimum unit:** 40 nodes, 320 GPUs.

- Attention: TP4 with sequence parallelism, plus DP80.
- MoE: EP320. Each GPU hosts one expert. 64 GPUs host redundant experts and shared experts.
- Shared expert treated as an always-on routed expert, so each token selects 9 experts.
- Point-to-point IB all-to-all, IBGDA for latency.
- Two micro-batches: overlap attention of one with dispatch, MoE, and combine of the other.
- Per-expert decode batches are usually within 256 tokens, so the MoE side is memory-bound.

```mermaid
flowchart LR
  req[Request] --> prefill[Prefill cluster]
  prefill --> kv[KV cache]
  kv --> decode[Decode cluster]
  decode --> tok[Output tokens]
  prefill -.->|optional persist| disk[Disk or 3FS prefix cache]
  disk -.->|cache hit| decode
```

V4.1 Flash changes the prefill arithmetic. CED lets most prompt tokens skip a full decoder pass. The paper says prefill activates 8B parameters and decode activates 16B ([arXiv:2609.19969](https://arxiv.org/abs/2609.19969)). SWA Bounded Replay reconstructs sliding-window KV by replaying only the last \(n_{\mathrm{win}}\) tokens, with \(n_{\mathrm{win}}=128\) in the config, so persistent cache need not store SWA KV.

## Expert parallelism and load

Expert parallelism shards experts across GPUs. Dispatch sends token activations to the GPUs that own the chosen experts. Combine returns the expert outputs.

DeepEP provides high-throughput dispatch and combine for training and prefill, and low-latency kernels for decode, including FP8 dispatch ([DeepEP](https://github.com/deepseek-ai/DeepEP)). The current README also lists experimental Engram remote memory access, which matches V4.1's host-memory Engram tables.

EPLB takes estimated expert loads and emits a replication and placement plan ([EPLB](https://github.com/deepseek-ai/EPLB)). Hierarchical packing is for prefill, when expert groups can stay on-node. Global packing is for decode, when EP is wider. Load prediction itself is out of scope for that repo; a moving average of recent traffic is the usual estimator.

## Disaggregation

Disaggregation means prefill and decode run on different pools, sometimes with a separate cache store. V3 already separates the two stages onto different minimum units ([arXiv:2412.19437](https://arxiv.org/abs/2412.19437)). 3FS lists KV cache for inference as a target workload and reports KV cache read throughput on its test cluster ([3FS](https://github.com/deepseek-ai/3FS)).

V4 describes a heterogeneous KV cache with on-disk storage for shared-prefix reuse ([DeepSeek-V4, arXiv:2606.19348](https://arxiv.org/abs/2606.19348)). V4.1 splits long-lived global KV from short-lived encoder SWA KV in host memory ([arXiv:2609.19969](https://arxiv.org/abs/2609.19969)).

The engineering reason is the OpenRouter workload mix: agentic requests are long, input-heavy, and reread their own prefixes ([State of AI 2026](https://openrouter.ai/state-of-ai/2026)). Prefill capacity, decode capacity, and cache capacity saturate independently.

## Context caching on the DeepSeek API

DeepSeek enables context caching on disk by default ([Context Caching](https://api-docs.deepseek.com/guides/kv_cache/)). A hit requires a persisted prefix unit. Persistence happens:

1. at request boundaries, at the end of user input and the end of model output,
2. when a common prefix is detected across requests,
3. at fixed token intervals on long inputs or outputs.

A later request hits only if it fully matches a persisted prefix unit. Example from the docs: after `A+B`, a request `A+C` misses; the system may then persist `A`, and a later `A+D` can hit on `A`.

The docs also say that sliding-window attention changed prefix storage and matching relative to earlier models. Cache construction takes seconds. Unused cache is cleared, usually within hours to days. Hits are best-effort.

The `usage` object reports `prompt_cache_hit_tokens` and `prompt_cache_miss_tokens`. Price those separately. See [08-inference-economics.md](08-inference-economics.md).

## Open infra repos

| Repo | What it does |
| --- | --- |
| [FlashMLA](https://github.com/deepseek-ai/FlashMLA) | Attention kernels. Originally MLA decode on Hopper. Current README: V4.1 sparse prefill and decode with FP8 / FP4 KV, plus fused norm / RoPE / attention kernels. 2026-09-30 release dropped Hopper and V3 / V3.2 / V4.0. |
| [DeepEP](https://github.com/deepseek-ai/DeepEP) | Expert-parallel all-to-all for dispatch and combine. |
| [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) | FP8, FP4, and BF16 GEMMs, MoE GEMMs, indexer scoring, MegaMoE. |
| [DualPipe](https://github.com/deepseek-ai/DualPipe) | Training pipeline schedule. Not a serving runtime. |
| [EPLB](https://github.com/deepseek-ai/EPLB) | Expert replication and placement. |
| [3FS](https://github.com/deepseek-ai/3FS) | Distributed filesystem for dataloaders, checkpoints, and KV cache. |
| [open-infra-index](https://github.com/deepseek-ai/open-infra-index) | Index of the above, including Open Source Week notes. |

Day 6 of Open Source Week published production V3 / R1 figures: 73.7k input tokens per second and 14.8k output tokens per second per H800 node, and a 545% cost profit margin under the assumptions in that note ([open-infra-index](https://github.com/deepseek-ai/open-infra-index)). Those figures describe the 2025 V3 / R1 service, not V4.1 Flash.

## Self-hosting tiers

These tiers are planning categories, not a claim that a given stack is production-ready for every checkpoint.

### Tier 1: full weights on multi-GPU nodes

The V4.1 Flash minimal inference README converts weights for tensor-parallel rank files and shows `MP=8` as the example ([inference README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/inference/README.md)). That is an 8-GPU node shape for the reference runtime, not a throughput recipe.

Production serving of the full MoE belongs in engines that already implement expert parallelism and the matching attention kernels, typically SGLang or vLLM, plus FlashMLA / DeepGEMM / DeepEP where those engines have integrated them. This note does not claim a specific version matrix. Check the engine's current DeepSeek-V4.1 support before buying hardware.

Memory lower bound, order of magnitude only: the 1214 Hub API reports `totalFileSize` 510304183238 bytes, about 510 GB of checkpoint files ([HF API](https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash-1214)). Eight 80 GB GPUs provide 640 GB of HBM before runtime overhead, activations, and KV cache. That arithmetic shows why an 8-GPU node is the reference conversion shape, and why long-context concurrency still depends on the 890-byte global KV footprint from the paper.

V3 decode, as published, wanted 320 GPUs for the latency-oriented unit. Full-model self-hosting of the frontier MoE is a cluster problem.

### Tier 2: quantized full model

The official V4.1 checkpoint is already FP8 with FP4 experts. Further quantization, including community GGUF builds listed on the Hub, trades quality and kernel support for smaller memory. Measure task success after quantization. Do not assume the paper's benchmarks survive an unofficial quant.

### Tier 3: distilled or small dense models

R1 distilled students from 1.5B to 70B are dense models that fit far smaller machines ([DeepSeek-R1, arXiv:2501.12948](https://arxiv.org/abs/2501.12948)). They are the right tier for local experiments on reasoning traces. They do not reproduce V4.1 Flash architecture, multimodal input, or 1M-context CSA2.

### Tier 4: do not self-host

For most product traffic, the DeepSeek API or an OpenRouter provider is the rational default. OpenRouter reports 50 providers serving DeepSeek V4.1 Flash 1017 in November 2026, with a wide effective-price spread ([State of AI 2026](https://openrouter.ai/state-of-ai/2026)). The lab shootout exists to measure that spread yourself.

## What "supported" means

A model card with `inference` code is not a serving stack. The V4.1 README calls that code a readable reference implementation, not a production engine. Kernel support, cache format, and chat encoding all move. The 1214 card says `encoding.py` is authoritative if it disagrees with `chat_template.jinja` ([HF card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)).
