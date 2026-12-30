# Attention and KV cache

Sources: [`config.json`](../data/sources/config.json), [`inference/model.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/inference/model.py), [`data/kv_cache.json`](../data/kv_cache.json), [`data/tensors.csv`](../data/tensors.csv). Script: [`lab/teardown/kv_cache.py`](../lab/teardown/kv_cache.py).

## Attention variant

This is latent attention with one KV head. `num_key_value_heads=1`, `head_dim=512`. The same 512-d latent is the key and the value. There is no separate V projection in the header: each layer has `attn.wkv.weight` with shape `[512, 5120]`.

Query path:

- `wq_a`: `[1280, 5120]`
- `wq_b`: `[32768, 1280]` = 64 heads x 512

Output path:

- `wo_a`: `[8192, 4096]`
- `wo_b`: `[5120, 8192]`
- `o_groups=8`, `o_lora_rank=1024`

RoPE applies to the last 64 channels. Compressed layers use `compress_rope_theta=160000`. Pure SWA layers disable YaRN and use `rope_theta=10000`.

Every layer keeps a 128-slot SWA cache. Layers with `compress_ratio > 0` also attend to up to 512 compressed positions selected by the indexer.

## KV bytes per token

Formats from `model.py`:

- compressed main KV: MXFP4 E2M1, one E4M3 scale per 16 channels
- indexer K: MXFP4 E2M1, one E8M0 scale per 32 channels
- SWA KV: FP8 E4M3, one E8M0 scale per 32 channels

Math, from [`data/kv_cache.json`](../data/kv_cache.json):

```
main entry     = 512/2 + 512/16 = 256 + 32 = 288 bytes
indexer entry  = 128/2 + 128/32 = 64 + 4  = 68 bytes
SWA slot       = 512 + 512/32   = 512 + 16 = 528 bytes
```

Only four layers store global KV. Amortized per token:

```
L2  ratio 2: (288+68)/2 = 178
L8  ratio 2: (288+68)/2 = 178
L14 ratio 2: (288+68)/2 = 178
L20 ratio 1: (288+68)/1 = 356
total = 890 bytes/token
```

That matches the paper and the original V4.1 Flash model card figure of 890 bytes per token.

If every compressed layer kept its own cache, the same format would cost 10,324 bytes/token. Sharing is an 11.6x reduction on the global cache.

## Window cache

SWA storage is bounded by the window, not by sequence length:

```
(40 backbone + 3 DSpark) * 128 * 528 = 2,906,112 bytes = 2.906 MB
```

At 1,048,576 tokens, global KV is `890 * 1048576 = 933,232,640` bytes = 0.933 GB per sequence. Window KV stays 2.906 MB.

## CED effect

The paper says decoder global KV is projected from the final encoder hidden state, so prefill can skip most decoder global-KV work. The released `model.py` still constructs decoder layers with their own `wkv` for SWA. Decoder global KV is read from layer 20's cache. Prefill of decoder SWA is a separate replay path in the paper (SWA Bounded Replay). The reference generator is plain autoregressive sampling and does not implement the production replay schedule.
