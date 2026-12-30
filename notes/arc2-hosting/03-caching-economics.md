# Caching economics

## DeepSeek list prices for 1214

From [DeepSeek Models & Pricing](https://api-docs.deepseek.com/quick_start/pricing), model `deepseek-flash`, version DeepSeek-V4.1-Flash-1214:

| | Off-peak | Peak |
| --- | --- | --- |
| Cache hit input / 1M | $0.003 | $0.006 |
| Cache miss input / 1M | $0.15 | $0.30 |
| Output / 1M | $0.60 | $1.20 |

Off-peak cache hit is 50x cheaper than off-peak cache miss ($0.003 versus $0.15). Peak keeps the same ratio.

The 2026-12-14 changelog says 1214 kept the same API name and the same prices as the previous Flash snapshot.

## Why agents care

OpenRouter State of AI 2026 ([openrouter.ai/state-of-ai/2026](https://openrouter.ai/state-of-ai/2026)) reports, for the period through November 2026:

- In November, agentic API keys sent 79% of tokens, up from 19% in December 2025.
- In October, the average agentic request carried 86,200 tokens, compared with about 3,500 for keys classified as human.
- Compared with a cached input token, the average uncached input token costs the end user nearly 8x as much, and the average output token costs 28x as much. Those are platform-wide averages, not DeepSeek-only rates.
- By November, the median agentic cache rate among 75 open-weight providers was 91%. DeepSeek is listed at 99%.
- DeepSeek's effective price fell 90% from $0.34 to $0.03 per million tokens, driven by cheaper releases and a cache-rate jump from 8% to 91%.

Those State of AI figures predate 1214. They describe the serving environment 1017 already occupied. 1214 inherits the same DeepSeek cache-hit tariff.

## Worked tariff example

Take a 86,200-token agentic request, the October average from State of AI, and assume the whole prompt is a cache hit except a 2,000-token suffix. This is an illustration, not a measured 1214 trace.

Off-peak DeepSeek tariff:

- 84,200 cached tokens * $0.003 / 1M = $0.0002526
- 2,000 miss tokens * $0.15 / 1M = $0.0003
- input total about $0.00055

If the same 86,200 tokens all miss:

- 86,200 * $0.15 / 1M = $0.01293

The hit path is about 23x cheaper on input for that split. Output is billed separately at $0.60 / 1M off-peak.

OpenRouter cache-read prices for 1214 are not uniform. See [`data/providers.csv`](../../data/providers.csv). A provider can undercut DeepSeek on miss price and still charge more on cache read, or the reverse. PrimaLabs, the cheapest prompt endpoint in the scrape, lists cache read at $0.018 / 1M, above DeepSeek's $0.003 off-peak hit price.
