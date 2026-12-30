# Teardown measurement scripts

These scripts reproduce every derived number in the notes. They read public
Hugging Face metadata and safetensors headers. They do not download weight
payloads.

```bash
python3 lab/teardown/run_all.py
```

| Script | Output |
| --- | --- |
| `fetch_sources.py` | `data/sources/`, `data/sources_manifest.json` |
| `read_headers.py` | `data/tensors.csv`, `data/headers/`, `data/headers_summary.json` |
| `analyze_tensors.py` | `data/param_summary.json`, `data/component_breakdown.csv`, `data/dtype_breakdown.csv` |
| `kv_cache.py` | `data/kv_cache.json`, `data/layer_roles.csv` |
| `tokenizer_stats.py` | `data/tokenizer_stats.json`, `data/special_tokens.csv` |
| `config_diff.py` | `data/config_fields.csv`, `data/config_diff.json` |
| `scrape_openrouter.py` | `data/providers.csv`, `data/providers_summary.json` |
| `hosting_math.py` | `data/hosting_math.json` |

Counting rules are in `analyze_tensors.py`. KV math is in `kv_cache.py`.
OpenRouter latency and throughput come from the public model page because the
endpoints API returned null for those fields at fetch time.
