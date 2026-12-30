# Layer stack

Sources: [`config.json`](../data/sources/config.json), [`inference/model.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/inference/model.py), [`data/layer_roles.csv`](../data/layer_roles.csv), [`data/tensors.csv`](../data/tensors.csv), and the V4.1 paper ([arXiv:2609.19969](https://arxiv.org/abs/2609.19969)).

## What the checkpoint actually contains

Every backbone layer is an MoE layer. There is no dense FFN replacement of the V3 `first_k_dense_replace=3` kind. Header names show `layers.{0..39}.ffn.experts.{0..383}` on all 40 layers.

The paper describes a Causal Encoder-Decoder: layers 0-19 are the causal encoder, layers 20-39 are the decoder. Config evidence for that split is the compression schedule and the KV source list, not a separate module name.

| Layer ids | `compress_ratios` | Role from config + `model.py` |
| --- | --- | --- |
| 0, 1 | 0 | SWA only |
| 2, 8, 14 | 2 | CSA2 Full: owns compressed KV and indexer K |
| 3-7, 9-13, 15-19 | 2 | CSA2 Reuse, except index sources |
| 20 | 1 | CSA2 Full and hierarchical candidate source |
| 24, 28, 32, 36 | 1 | CSA2 Reindex |
| other decoder layers | 1 | CSA2 Reuse |
| 40, 41, 42 (`mtp.0..2`) | 0 | DSpark SWA draft stages |

Index sources that are not KV sources are 24, 28, 32, and 36. Those layers rescore shared indexer K and emit fresh top-512 indices. Reuse layers consume the latest indices.

Engram modules sit on layers 1 and 14. Header tensors: `layers.1.engram.*` and `layers.14.engram.*`.

mHC parameters exist on every backbone layer and every DSpark stage: `hc_attn_fn`, `hc_ffn_fn`, bases, and scales. `hc_mult=4`.

## Diagram

```mermaid
flowchart TB
  tok[Token ids] --> emb[embed.weight BF16]
  img[Image patches] --> vit[ViT 32 layers] --> align[Aligner MLP] --> emb
  emb --> hc[Expand to 4 mHC streams]
  hc --> e0[L0 SWA + MoE]
  e0 --> e1[L1 SWA + Engram + MoE]
  e1 --> enc[L2-L19 CSA2 ratio 2]
  enc --> kv2[KV source L2]
  enc --> kv8[KV source L8]
  enc --> kv14[KV source L14 + Engram]
  enc --> dec[L20-L39 CSA2 ratio 1]
  dec --> kv20[KV source L20 Full + candidate pool]
  dec --> re[Reindex L24 L28 L32 L36]
  dec --> head[Collapse mHC + lm_head]
  head --> ds[DSpark mtp.0-2 draft block 5]
```

## Cross-layer KV sharing

`Attention` in `model.py` builds a compressor only when `layer_id` is in `kv_source_layers`. Other compressed layers read `shared_attn.compress_kv`. Indexer K is owned only by KV source layers (`Indexer.owns_k`). Index sources that do not own K still run `wq_b` and `weights_proj`.

Measured extra tensors confirm the split:

- compressor tensors exist only on layers 2, 8, 14, and 20
- `indexer.wk` and `indexer.k_norm` exist only on those four layers
- `indexer.wq_b` and `indexer.weights_proj` exist on the eight index source layers

Layer 20 has `compressor.wkv` and no `compressor.wgate`, matching `compress_ratio=1`. Layers 2, 8, and 14 have both `wkv` and `wgate`.

## Residual path

Each block keeps `hc_mult=4` copies of the 5120-d stream. Attention and FFN each collapse the copies, run the sublayer, then expand back through a Sinkhorn-normalized combine matrix. The reference forward uses Single-Pass mHC: the mix computed by one sublayer is consumed by the next. See [notes/07-novel-bits.md](07-novel-bits.md).
