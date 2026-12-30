# Novel bits in this checkpoint

Sources: V4.1 paper [arXiv:2609.19969](https://arxiv.org/abs/2609.19969), V4 paper [arXiv:2606.19348](https://arxiv.org/abs/2606.19348), [`config.json`](../data/sources/config.json), [`inference/engram.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/inference/engram.py), [`inference/model.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/inference/model.py), 1214 model card, DeepSeek changelog entry dated 2026-12-14.

## Engram

Config places Engram on layers 1 and 14. Measured tables:

- layer 1: 384,006,168 x 256 FP8 = 98.306 GB
- layer 14: 384,016,682 x 256 FP8 = 98.308 GB
- tables total: 196.614B parameters, 196.614 GB

The paper states 196B Engram parameters, n-gram orders {2,3,4}, 8 hash heads, embedding dim 2048 per order, about 16M entries per head, FP8 tables and projections. Config `engram_n_heads=8` and `engram_head_dim=256` give 2048 dims per order.

`engram.py` compresses the tokenizer by NFKC/lowercase normalization. Config records `engram_compressed_vocab_size=99092`. Hash multipliers are derived from that size. Lookups stop at image spans.

The paper says V4.1 omitted the short causal convolution from the original Engram design. The reference `Engram` module has hash lookup, `wkv`, and a gated residual write. It has no convolution tensor in the header.

## Single-Pass mHC

V4 introduced mHC with `hc_mult=4`. The V4.1 paper replaces the multi-pass residual mix with Single-Pass mHC: each block consumes mix coefficients produced by the previous block. The reference `Block.forward` implements that shift. Deployment fusion into Mega-mHC is described in the paper and is not reimplemented as a fused kernel in the readable `model.py` beyond the TileLang helpers in `kernel.py`.

## CED, CSA2, hierarchical indexer

These are V4.1 architecture items, present in the 1214 config:

- 20+20 encoder/decoder split
- CSA2 Full / Reindex / Reuse
- candidate pool from layer 20: 2048 blocks of 8 = 16,384 candidate positions
- FP4 main KV

V4-Flash used compression ratios 4 and 128 and `num_hash_layers=3`. V4.1 Flash uses ratios 1 and 2 and Engram instead of hash layers.

## What 1214 changes versus 1017 and the September release

Documented:

- same `config.json` bytes
- model card: parallel tool calling, shorter end-to-end task time at comparable output length
- benchmarks on the 1214 card, including Terminal-Bench 4.1 61.1 versus 39.2 on 1017
- DeepSeek changelog 2026-12-14: API name stays `deepseek-flash`, pricing unchanged
- 1214 repo adds `chat_template.jinja`, marked reference-only. The September card said that release had no Jinja template

Undocumented:

- which training or data changes produced the 1214 weights
- whether the tokenizer or encoding.py changed beyond the model-card statement that 1214 encoding matches 1017 except for special-token handling in user text, as summarized by the vLLM recipe
- any architecture delta. The config identity argues against one

1214 is a weight update on the V4.1 Flash architecture, not a new config.
