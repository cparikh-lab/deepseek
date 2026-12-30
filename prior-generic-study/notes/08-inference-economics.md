# 08. Inference economics

This note uses two primary sources: OpenRouter's State of AI 2026, covering December 2025 through November 2026, and the DeepSeek API pricing and caching docs as fetched for these notes. Prices change. Re-read the live pages before making a purchasing decision.

## Open-weight tokens versus spend

OpenRouter reports 3.13 quadrillion tokens and 209 billion requests in the study window ([State of AI 2026](https://openrouter.ai/state-of-ai/2026)).

Open-weight share of tokens:

- 31% in the week of 2025-12-01
- 73% in the week of 2026-11-09
- 78% in the week of 2026-11-23

Spend did not follow. Closed-weight models still take nearly three-quarters of every dollar spent on OpenRouter. Open-weight spend sat near 10% through March, then nearly doubled in two weeks in July, from 15% to 29%.

DeepSeek's share of open-weight totals over the full period, stealth tokens excluded:

- 46% of open-weight tokens
- 31% of open-weight spend

Z.ai nearly matched DeepSeek's open-weight spend on roughly a third of the tokens. Token leadership is not spend leadership.

The report's prose on Figure IV.3 says DeepSeek's open-weight share fell from 30% in January to 17% in March, then rose after V4 Flash in late April, reaching 65% by November. In the week of 2026-11-09, V4.1 Flash 1017 alone handled nearly half of all open-weight tokens.

## Why blended price fell

From the first full week of January 2026 to the week of 2026-11-23, blended price per million paid tokens fell from $0.88 to $0.14, an 84% drop ([State of AI 2026](https://openrouter.ai/state-of-ai/2026)).

OpenRouter's Shapley decomposition of that decline:

| Driver | Share of the decline |
| --- | --- |
| Prompt caching | 33 percentage points |
| Traffic migrating to open-weight models | 28 percentage points |
| More input-heavy traffic mix | 16 percentage points |
| Newer models launching at lower prices | 3 percentage points |

Caching is the largest single component. The cached share of paid input rose from 28% to 85%. Agentic cache rates rose from 55% of agentic input tokens in the week of 2025-12-01 to 91% in the week of 2026-11-09.

The report also states that, compared with a cached input token, the average uncached input token costs nearly 8 times as much, and the average output token costs 28 times as much.

DeepSeek's own blended price on OpenRouter fell 90%, from $0.34 to $0.03 per million tokens. The report attributes that drop to cheaper new releases (43 percentage points of the change) and a cache-rate jump from 8% to 91%.

## Provider spread for the same weights

Once weights are public, providers compete. In November 2026, 50 providers served DeepSeek V4.1 Flash 1017 on OpenRouter ([State of AI 2026](https://openrouter.ai/state-of-ai/2026)). Between 2026-10-31 and 2026-11-30, effective prices for that model spanned nearly 17 times, from $0.0064 to $0.107 per million tokens, with a token-weighted average of $0.019.

The report's explanation is not "the market failed to find one price". Routing depends on speed, uptime, cache hit rate, and capacity, not list price alone. After OpenRouter rebuilt its default router in late October 2026, ranking used realized effective price, time to first token, throughput, reliability, rate limits, and tool-call quality.

A provider shootout that leaves fallbacks enabled will not measure one provider. The lab sets `allow_fallbacks` to false. See [lab/README.md](../lab/README.md).

## DeepSeek API cache-hit versus cache-miss pricing

Current official prices, per 1M tokens ([Models and Pricing](https://api-docs.deepseek.com/quick_start/pricing/)):

| Model id | Version served | Input cache hit, off-peak / peak | Input cache miss, off-peak / peak | Output, off-peak / peak |
| --- | --- | --- | --- | --- |
| `deepseek-flash` | DeepSeek-V4.1-Flash-1214 | $0.003 / $0.006 | $0.15 / $0.30 | $0.60 / $1.20 |
| `deepseek-v4-pro` | DeepSeek-V4-Pro-0813 | $0.022 / $0.044 | $0.66 / $1.32 | $1.98 / $3.96 |

Off-peak rates are half of peak rates. Peak hours are 01:00-04:00 and 06:00-10:00 UTC, Monday through Friday, excluding Chinese public holidays.

On `deepseek-flash` off-peak, a cache-miss input token costs \(0.15 / 0.003 = 50\) times a cache-hit input token. Output costs \(0.60 / 0.003 = 200\) times a cache-hit input token. Those ratios are arithmetic on the published table, not a separate DeepSeek claim.

Worked example, off-peak `deepseek-flash`, 100,000 input tokens and 1,000 output tokens:

- All input miss: \(0.1 \times 0.15 + 0.001 \times 0.60 = \$0.0156\)
- All input hit: \(0.1 \times 0.003 + 0.001 \times 0.60 = \$0.0009\)

The output term is identical. The input term changes by the hit rate. Agent loops that resend a long stable prefix live or die on that hit rate.

The API reports hits in `usage.prompt_cache_hit_tokens` and misses in `usage.prompt_cache_miss_tokens` ([Context Caching](https://api-docs.deepseek.com/guides/kv_cache/)). OpenRouter reports cache hits in `usage.prompt_tokens_details.cached_tokens` ([OpenRouter API overview](https://openrouter.ai/docs/api-reference/overview)).

## Cache stability is an application problem

DeepSeek's hit rule is prefix-unit equality, not fuzzy overlap ([Context Caching](https://api-docs.deepseek.com/guides/kv_cache/)). A timestamp, a request id, or a shuffled tool list at the front of the prompt destroys the hit. The cache-prefix lab exists to measure that, not to assume it.

V4.1's smaller KV cache is the supply-side counterpart. The September 2026 API note says V4.1 Flash needs one quarter the HBM and one eighth the SSD storage of the previous generation, and that cache-hit charges are often a large share of agent cost ([V4.1 Flash release note](https://api-docs.deepseek.com/news/news260910/)).

## What OpenRouter numbers are not

OpenRouter is one marketplace. The report says so. DeepSeek's own API traffic, first-party apps, and private deployments are outside that sample. Token share on OpenRouter is not DeepSeek revenue, and blended OpenRouter prices are not the DeepSeek list prices in the table above.
