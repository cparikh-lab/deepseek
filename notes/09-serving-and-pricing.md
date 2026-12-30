# Serving and pricing summary

This note is the short form. Arc 2 has the provider scrape, cache economics, and self-host math.

## Self-host footprint

Measured checkpoint payload: 510.286 GB ([`data/hosting_math.json`](../data/hosting_math.json)).

A single H200 (141 GB) or B200 (180 GB) cannot hold the checkpoint. An 8x H200 node has 1,128 GB. An 8x B200 node has 1,440 GB. Both fit the weights with leftover HBM. Engram tables are 196.614 GB and are the usual CPU-offload candidate. The vLLM recipe sets `vram_minimum_gb: 614` and documents Engram CPU offload.

Global KV is 0.933 GB per 1M-token sequence. Window KV is 2.906 MB for the whole stack.

## Engines with documented support

- vLLM recipe: [recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash). 1214 is an opt-in variant. The recipe states verified badges were measured on the September checkpoint.
- SGLang cookbook: [docs.sglang.io/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1](https://docs.sglang.io/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1). 1214 commands are published. The cookbook says stock pip SGLang cannot serve V4.1 Flash yet and points at preview images.
- DeepSeek reference code in `inference/` is a correctness reference, not a production server.

## DeepSeek API

From [Models & Pricing](https://api-docs.deepseek.com/quick_start/pricing), fetched for this teardown:

Model name `deepseek-flash` is served by DeepSeek-V4.1-Flash-1214.

| | Off-peak | Peak |
| --- | --- | --- |
| Input cache hit / 1M | $0.003 | $0.006 |
| Input cache miss / 1M | $0.15 | $0.30 |
| Output / 1M | $0.60 | $1.20 |

Peak hours: 01:00-04:00 and 06:00-10:00 UTC, Monday-Friday, excluding Chinese public holidays. Context 1M. Max output 384K. Vision supported. Concurrency limit 2500.

## OpenRouter

Catalog slug: `deepseek/deepseek-v4.1-flash-1214`. On 2026-12-30 the endpoints API listed 72 endpoints from 48 providers. Prompt prices ran from $0.03 to $0.90 per 1M tokens. Full table: [`data/providers.csv`](../data/providers.csv). Details: [notes/arc2-hosting/01-provider-landscape.md](arc2-hosting/01-provider-landscape.md).
