# Labs

Hands-on measurements. Scripts read `OPENROUTER_API_KEY` from the environment and use only the Python standard library. Result tables are empty until you fill them. Do not paste invented numbers into this file.

Default model id: `deepseek/deepseek-v4.1-flash-1214`, which OpenRouter listed with a 1,048,576-token context when these notes were written. Confirm the id on [OpenRouter models](https://openrouter.ai/models) before a run.

Provider routing: every script sets `provider.allow_fallbacks` to `false`. If you also pass `--provider`, the script sets `provider.order` to that slug. See [OpenRouter provider selection](https://openrouter.ai/docs/guides/routing/provider-selection).

```bash
export OPENROUTER_API_KEY=...   # do not commit this
python3 lab/provider_shootout.py --help
python3 lab/cache_prefix_stability.py --help
python3 lab/effort_cost.py --help
```

Streaming responses are SSE. OpenRouter may send comment lines starting with `:`; the scripts ignore those ([streaming docs](https://openrouter.ai/docs/api-reference/streaming)).

## Lab 1. Provider shootout

**Question.** For the same weights, how do providers differ on TTFT, output tokens per second, cache hits, cost, and task success?

**Script.** [`provider_shootout.py`](provider_shootout.py)

**What to measure, per provider and per prompt:**

- TTFT: time from request start to the first streamed content or reasoning token.
- Output tokens per second: completion tokens divided by time from first token to last token.
- Cache hits: `usage.prompt_tokens_details.cached_tokens` when present.
- Cost: OpenRouter usage cost fields when present; otherwise record token counts and price them yourself from the provider's listed rates.
- Task success: exact match or unit-test pass on the fixed prompts in the script. Edit the prompts if your task is different, and say so in the table.

**Protocol.**

1. Pin one provider with `--provider` and fallbacks disabled.
2. Run the same prompt set at least three times, cold and warm if you care about cache.
3. Repeat for each provider you can actually route to.
4. Record failures and timeouts as failures, not as missing rows.

### Results

| Provider | Prompt id | Run | TTFT ms | Output tok/s | Cached tokens | Cost | Success | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  |  |

## Lab 2. Cache-prefix stability

**Question.** Which prompt edits destroy a cache hit?

**Script.** [`cache_prefix_stability.py`](cache_prefix_stability.py)

DeepSeek's API hits only on a fully matched persisted prefix unit ([caching docs](https://api-docs.deepseek.com/guides/kv_cache/)). OpenRouter providers may implement cache differently. Measure both if you use both.

**What to measure:**

- Cached tokens on request 1 (usually cold).
- Cached tokens on request 2 with an identical prefix and a new suffix.
- Cached tokens after each mutation: timestamp in the system prompt, reordered tools, changed whitespace, changed model id.

### Results

| Case | Cached tokens | Prompt tokens | Hit rate | Notes |
| --- | --- | --- | --- | --- |
| Cold first request |  |  |  |  |
| Identical prefix, new user suffix |  |  |  |  |
| Timestamp inserted at start |  |  |  |  |
| Tool order swapped |  |  |  |  |
| Trailing whitespace change |  |  |  |  |

## Lab 3. Reasoning effort versus cost

**Question.** On V4.1 Flash, how do effort settings change output tokens, latency, and task success?

**Script.** [`effort_cost.py`](effort_cost.py)

The V4.1 card documents a continuous effort integer from 1 to 100 ([HF card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)). OpenRouter may or may not pass that field through. If the provider ignores it, record that as the result.

**What to measure:** completion tokens, reasoning tokens if reported, wall time, success on a small fixed set of checkable questions.

### Results

| Effort | Prompt id | Completion tokens | Wall ms | Success | Notes |
| --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |
|  |  |  |  |  |  |
|  |  |  |  |  |  |

## Lab 4. Direct DeepSeek API cache accounting (optional)

If you also have a DeepSeek API key, repeat Lab 2 against the DeepSeek API base URL `https://api.deepseek.com` with model `deepseek-flash` and read `prompt_cache_hit_tokens` and `prompt_cache_miss_tokens`. Price the run with the live [pricing page](https://api-docs.deepseek.com/quick_start/pricing/). No script is required; the OpenRouter scripts are the ones this repo ships. Keep the result table here if you run it.

| Case | Hit tokens | Miss tokens | Output tokens | Off-peak or peak | Cost | Notes |
| --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |  |
|  |  |  |  |  |  |  |
