# DeepSeek-V4.1-Flash-1214 teardown

Engineer-grade teardown of one checkpoint: `deepseek-ai/DeepSeek-V4.1-Flash-1214` on Hugging Face (revision `1589ebaad349c28fa53ee02584ff0b48c1728522`). Every measured number below is derived from public metadata or safetensors headers. Full weights were not downloaded.

Arc 1 covers model internals. Arc 2 covers hosting and serving.

## Headline findings

| Finding | Value | Source |
| --- | --- | --- |
| Logical parameter count | 763,205,315,794 | [data/param_summary.json](data/param_summary.json), [lab/teardown/analyze_tensors.py](lab/teardown/analyze_tensors.py) |
| Checkpoint payload | 510.286 GB | [data/headers_summary.json](data/headers_summary.json) |
| Routed experts | 543.582B logical params, 271.791 GB packed MXFP4 | [data/component_breakdown.csv](data/component_breakdown.csv) |
| Engram tables | 196.614B params, 196.614 GB FP8 | [data/param_summary.json](data/param_summary.json) |
| Derived decode active params | 16.793B | [data/param_summary.json](data/param_summary.json) |
| Derived encoder-only prefill active params, excluding embed and lm_head | 8.601B | [data/param_summary.json](data/param_summary.json) |
| Global KV cache | 890 bytes/token | [data/kv_cache.json](data/kv_cache.json), [lab/teardown/kv_cache.py](lab/teardown/kv_cache.py) |
| MXFP4 expert payload vs BF16 equivalent | 278.586 GB vs 1,114.343 GB | [data/param_summary.json](data/param_summary.json) |
| OpenRouter 1214 endpoints on 2026-12-30 | 72 endpoints, 48 providers, prompt $0.03 to $0.90 per 1M | [data/providers.csv](data/providers.csv) |

Hugging Face reports the same 763,205,315,794 total. That Hub total unpacks the I8 expert tensors. The packed stored-element count is 508,182,659,298. See [notes/05-quantization-mxfp4.md](notes/05-quantization-mxfp4.md).

The paper states 552B backbone parameters, 196B Engram parameters, 8B active on prefill, and 16B active on decode ([arXiv:2609.19969](https://arxiv.org/abs/2609.19969)). The derived active counts above are tensor-accounting estimates, not profiler measurements. They land near those published figures.

`config.json` for 1214, 1017, and the September V4.1 Flash release is byte-identical (SHA-256 `8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879`). The 1214 change documented by DeepSeek is a weight and behavior update, including parallel tool calling, on the same architecture.

## Map of notes

Arc 1, model internals:

1. [notes/01-config-fields.md](notes/01-config-fields.md): every `config.json` field, plus diffs against V3, V3.2, and V4.
2. [notes/02-layer-stack.md](notes/02-layer-stack.md): encoder/decoder layout, CSA2 modes, Engram, mHC, DSpark.
3. [notes/03-moe-routing.md](notes/03-moe-routing.md): 384 routed experts, top-6, shared expert, VL bias.
4. [notes/04-attention-and-kv.md](notes/04-attention-and-kv.md): attention shapes and the 890 byte/token KV math.
5. [notes/05-quantization-mxfp4.md](notes/05-quantization-mxfp4.md): which tensors are MXFP4, FP8, BF16, or scales.
6. [notes/06-mtp.md](notes/06-mtp.md): the three DSpark draft layers stored under `mtp.*`.
7. [notes/07-novel-bits.md](notes/07-novel-bits.md): Engram, Single-Pass mHC, CED, and what 1214 changes versus earlier V4.1 Flash.
8. [notes/08-tokenizer-and-chat-template.md](notes/08-tokenizer-and-chat-template.md): vocab, special tokens, encoding.
9. [notes/09-serving-and-pricing.md](notes/09-serving-and-pricing.md): short serving and price summary. Arc 2 expands this.
10. [notes/10-open-questions.md](notes/10-open-questions.md): undocumented items.

Arc 2, hosting:

1. [notes/arc2-hosting/01-provider-landscape.md](notes/arc2-hosting/01-provider-landscape.md)
2. [notes/arc2-hosting/02-price-spread.md](notes/arc2-hosting/02-price-spread.md)
3. [notes/arc2-hosting/03-caching-economics.md](notes/arc2-hosting/03-caching-economics.md)
4. [notes/arc2-hosting/04-self-hosting.md](notes/arc2-hosting/04-self-hosting.md)
5. [notes/arc2-hosting/05-niche-providers.md](notes/arc2-hosting/05-niche-providers.md)

## Reproduce

```bash
python3 lab/teardown/run_all.py
```

Scripts live in [lab/teardown/](lab/teardown/). Raw outputs live in [data/](data/). Header reads use HTTP range requests: the first 8 bytes are the header length, then the JSON header.

## License

Notes and other prose are CC BY 4.0. Code under `lab/` is MIT. The split is explained in [LICENSE](LICENSE). Upstream weights remain under DeepSeek's MIT license and are not redistributed here.
