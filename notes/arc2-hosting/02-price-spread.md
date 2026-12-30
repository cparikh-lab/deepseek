# Why 1214 prices spread

Source: [`data/providers.csv`](../../data/providers.csv), fetched 2026-12-30. Only fields present in that scrape are used as evidence.

## Measured spread

On 72 endpoints:

- prompt: $0.03 to $0.90 per 1M, ratio 30.0
- completion: $0.10 to $3.65 per 1M, ratio 36.5

The State of AI 2026 page says DeepSeek V4.1 Flash 1017 had a 17x price range across providers in November. That figure is about 1017, not 1214. The 1214 scrape on 2026-12-30 is wider.

If priority/fast/ultrafast/flex tiers are excluded, 59 standard endpoints remain. Standard prompt prices still run from $0.03 to $0.65, ratio 21.7.

## What the scrape can support

Quantization, as reported by the provider to OpenRouter:

| Reported quantization | Endpoints | Prompt min | Prompt max | Prompt median |
| --- | --- | --- | --- | --- |
| mxfp4 | 3 | $0.030 | $0.066 | $0.036 |
| fp4 | 6 | $0.035 | $0.100 | $0.090 |
| fp8 | 33 | $0.050 | $0.700 | $0.1125 |
| unknown | 30 | $0.036 | $0.900 | $0.150 |

The cheapest endpoint is PrimaLabs `primalabs/mxfp4` at $0.03 / $0.15. The most expensive is Inferact vLLM `inferact-vllm/fast` at $0.90 / $3.65, service tier `priority`, quantization `unknown`.

Service tier is a second published axis. The CSV contains `priority`, `flex`, and `ultrafast` in addition to the default tier. Fast and priority endpoints sit at the top of the price range.

Cache-read prices also spread, from $0.00 to $0.085 per 1M. Fireworks flex endpoints list cache read as free. Cache price is not a fixed fraction of prompt price.

Context and max completion also differ. Advertised context is 1,000,000, 1,024,000, 1,040,000, or 1,048,576. Max completion ranges from 32,768 to 943,718. A cheaper endpoint is not always the full 1M output window.

## What the scrape cannot support

The endpoints payload does not name GPU type, interconnect, batch size, or kernel stack. Hardware and batching may affect price. That claim is not evidenced per provider in this dataset, so it stays open.

30 endpoints report `quantization=unknown`. Those rows cannot be used to rank precision against price.

Discount fields are present. Some rows show a non-zero `discount`. List price after discount is what the CSV records as `prompt_usd_per_m`.
