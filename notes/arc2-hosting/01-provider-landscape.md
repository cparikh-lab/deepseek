# Provider landscape

Fetch date: 2026-12-30. Script: [`lab/teardown/scrape_openrouter.py`](../../lab/teardown/scrape_openrouter.py). Table: [`data/providers.csv`](../../data/providers.csv). Summary: [`data/providers_summary.json`](../../data/providers_summary.json).

Primary endpoints:

- `https://openrouter.ai/api/v1/models`
- `https://openrouter.ai/api/v1/models/deepseek/deepseek-v4.1-flash-1214/endpoints`
- same endpoints path for `deepseek-v4.1-flash-1017` and `deepseek-v4.1-flash`

The endpoints API returned null `latency_last_30m` and `throughput_last_30m` for every 1214 endpoint. P50 latency and throughput were taken from the public model page payload and joined on `provider_slug` = endpoint `tag`.

## 1214 snapshot

| Quantity | Value |
| --- | --- |
| Endpoints | 72 |
| Providers | 48 |
| Quantization fp8 | 33 |
| Quantization unknown | 30 |
| Quantization fp4 | 6 |
| Quantization mxfp4 | 3 |
| Prompt price | $0.03 to $0.90 per 1M |
| Completion price | $0.10 to $3.65 per 1M |
| Context lengths advertised | 1,000,000 to 1,048,576 |
| Endpoints with page p50 latency | 71 of 72 |

Catalog default pricing on `/api/v1/models` for this slug matches DeepSeek off-peak list prices: $0.15 / $0.60 / $0.003 cache read per 1M.

## Sibling slugs on the same fetch

| Slug | Endpoints | Providers |
| --- | --- | --- |
| `deepseek/deepseek-v4.1-flash-1214` | 72 | 48 |
| `deepseek/deepseek-v4.1-flash-1017` | 54 | 35 |
| `deepseek/deepseek-v4.1-flash` | 30 | 19 |

Every 1214 row, including price, cache read, context, max completion, quantization, uptime, and page p50 latency/throughput, is in [`data/providers.csv`](../../data/providers.csv).

## Providers on 1214

Alchemy, Alibaba, Anyscale, Baidu, BaseTen, Chutes, Cloudflare, Cohere, Confidential AI, CoreWeave, Crusoe, DeepInfra, DeepSeek, DekaLLM, DigitalOcean, Doubleword, Featherless, Fireworks, Friendli, Hyperbolic, Inceptron, Inferact vLLM, InferenceNet, Inworld, Ionstream, Krea, Makora, Modal, ModelRun, Morph, Nex AGI, Parasail, Pareto Inference, Particle AI, Pearl Research, PrimaLabs, PrimeIntellect, Reka, Relace, River, Sail Research, SiliconFlow, StepFun, StreamLake, Tenstorrent, Together, Venice, Wafer.

Several providers publish more than one endpoint: spot, flex, fast/priority, ultrafast, or regional tags. The CSV keeps one row per endpoint.
