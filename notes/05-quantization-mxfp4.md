# Quantization and MXFP4

Sources: [`data/tensors.csv`](../data/tensors.csv), [`data/dtype_breakdown.csv`](../data/dtype_breakdown.csv), [`data/param_summary.json`](../data/param_summary.json), [`inference/convert.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/inference/convert.py), [`inference/model.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/inference/model.py).

## What the headers show

| dtype | tensors | stored elements | bytes | GB |
| --- | --- | --- | --- | --- |
| I8 | 47,232 | 278,585,671,680 | 278,585,671,680 | 278.586 |
| F8_E4M3 | 357 | 204,015,223,296 | 204,015,223,296 | 204.015 |
| F8_E8M0 | 47,589 | 23,563,015,184 | 23,563,015,184 | 23.563 |
| BF16 | 520 | 1,976,441,856 | 3,952,883,712 | 3.953 |
| F32 | 387 | 42,307,282 | 169,229,128 | 0.169 |

Payload total: 510,286,023,000 bytes = 510.286 GB. This matches `model.safetensors.index.json` metadata `total_size`.

## MXFP4 packing

Every I8 tensor is a routed-expert `.weight` in the backbone or DSpark. Example: `layers.0.ffn.experts.0.w1.weight` has shape `[2304, 2560]`. The matching scale is `F8_E8M0` with shape `[2304, 160]`.

`2560 * 2 = 5120`, the hidden size. `5120 / 32 = 160`, one UE8M0 scale per 32 logical inputs. `convert.py` states that expert tensors stored as `int8` hold two E2M1 values per byte.

Logical expert parameters = `2 * 278,585,671,680 = 557,171,343,360`. Hugging Face `safetensors.parameters.I8` reports that same unpacked count.

## Storage math

| Quantity | Bytes | GB |
| --- | --- | --- |
| Packed MXFP4 expert payload | 278,585,671,680 | 278.586 |
| Expert scales | 17,411,604,480 | 17.412 |
| Payload + scales | 295,997,276,160 | 295.997 |
| Same logical weights in BF16 | 1,114,342,686,720 | 1,114.343 |

BF16 would be 4.0x the packed payload, and 3.76x the payload-plus-scales total.

## Other tensors

- Attention, shared experts, routers, Engram tables, and most dense projections: FP8 E4M3 with E8M0 scales
- Engram tables: `layers.1.engram.embed.weight` `[384006168, 256]` FP8, plus scale `[384006168, 8]`
- Embeddings and lm_head: BF16 `[129280, 5120]`
- Compressor and indexer key projections: BF16 in the checkpoint. `model.py` promotes ratio>1 compressor weights to FP32 at runtime
- mHC projections and some norms: FP32
- Vision tower: BF16

The Hub `quant_method=fp8` label is incomplete. The checkpoint is mixed MXFP4 experts plus FP8 dense weights.
