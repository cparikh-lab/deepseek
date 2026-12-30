# Niche and specialist providers

Only providers that appear in the 2026-12-30 OpenRouter endpoints scrape, or that publish a primary serving document for this model, are listed. Marketing pages without a verifiable endpoint or engine doc are omitted.

## OpenRouter endpoints that are specialist or non-hyperscaler

From [`data/providers.csv`](../../data/providers.csv), 1214 rows whose provider is not DeepSeek, Together, Fireworks, or a large cloud brand:

| Provider | Tag | Quantization | Prompt $/1M | Completion $/1M | Page p50 tok/s |
| --- | --- | --- | --- | --- | --- |
| PrimaLabs | primalabs/mxfp4 | mxfp4 | 0.03 | 0.15 | 120 |
| ModelRun | modelrun/fp4 | fp4 | 0.035 | 0.22 | 97 |
| DekaLLM | dekallm | unknown | 0.036 | 0.30 | 114 |
| Wafer | wafer/us | mxfp4 | 0.036 | 0.35 | 133 |
| Pearl Research | pearl-research/fp4 | fp4 | 0.05 | 0.30 | 163 |
| Sail Research | sail-research/fp4 | fp4 | 0.09 | 0.24 | 160 |
| Hyperbolic | hyperbolic/fp4 | fp4 | 0.069878 | 0.27951 | see CSV |
| Inferact vLLM | inferact-vllm/fast | unknown | 0.90 | 3.65 | see CSV |
| Tenstorrent | tenstorrent/fp8 | fp8 | 0.05 | 0.80 | see CSV |
| Ionstream | ionstream | unknown | see CSV | see CSV | see CSV |
| Parasail | parasail/fp8 | fp8 | see CSV | see CSV | see CSV |
| Chutes | chutes/fp8 | fp8 | see CSV | see CSV | see CSV |
| Relace | relace/fp8 | fp8 | 0.10 | 0.40 | 129 |
| Morph | morph/fp8 | fp8 | 0.12 | 0.27 | 187 |

The full numeric row for every tag is in the CSV. "see CSV" means the value is present there and is omitted here only to keep this table short.

Tenstorrent is the only provider in the scrape whose name is a non-GPU accelerator vendor. The endpoint reports `fp8`. The scrape does not say which Tenstorrent card served the request.

Inferact vLLM is the expensive priority endpoint in this snapshot. The name matches the vLLM project, and the OpenRouter row does not publish the underlying GPU.

## Engine projects

- vLLM publishes a V4.1 Flash recipe and added 1214 as an opt-in checkpoint.
- SGLang publishes a V4.1 cookbook with a 1214 variant and DSpark flags.

Those are software projects, not token resellers. They matter for self-hosting.

## What is not claimed

No startup is described here as "best" or "fastest" beyond the scraped p50 numbers. No provider hardware is inferred from price. If a provider is absent from the 2026-12-30 scrape, it is absent from this note even if it served 1017 earlier in the year.
