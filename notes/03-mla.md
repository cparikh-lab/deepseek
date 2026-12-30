# 03. MLA, then sparse and compressed attention

Multi-head Latent Attention (MLA) is the V2 / V3 answer to KV cache size. Later models keep the same serving goal and change the mechanism. This note derives the V2 cache formula, then records what replaced it.

## The MHA cache baseline

For MHA, each token stores keys and values for every head. The V2 paper writes the cache as \(2 n_h d_h l\) elements per token ([DeepSeek-V2, arXiv:2405.04434](https://arxiv.org/abs/2405.04434)). With the V2 head counts \(n_h=128\) and \(d_h=128\), that is \(2 \times 128 \times 128 = 32768\) elements per token per layer, before multiplying by layer count and bytes per element.

GQA with \(n_g\) groups stores \(2 n_g d_h l\) elements. MQA is the \(n_g=1\) case. Both shrink the cache by sharing K and V. The V2 paper's ablation finds that this sharing costs quality relative to MHA.

## MLA: cache a latent, not per-head K and V

MLA jointly compresses keys and values into a latent vector \(\mathbf{c}_t^{KV} \in \mathbb{R}^{d_c}\):

\[
\mathbf{c}_t^{KV} = W^{DKV} \mathbf{h}_t.
\]

Up-projections \(W^{UK}\) and \(W^{UV}\) recover per-head keys and values when needed. At inference, only \(\mathbf{c}_t^{KV}\) must be cached for the content path, so that part of the cache is \(d_c l\) elements ([DeepSeek-V2, arXiv:2405.04434](https://arxiv.org/abs/2405.04434)).

RoPE does not commute with the low-rank compression in the form MLA needs. DeepSeek therefore uses decoupled RoPE: extra per-head queries \(\mathbf{q}_{t,i}^{R}\) and a shared RoPE key \(\mathbf{k}_t^{R}\) of dimension \(d_h^{R}\). The RoPE key is also cached. Total KV cache per token is

\[
(d_c + d_h^{R})\, l
\]

elements.

V2 and V3 set \(d_c = 512\) and \(d_h^{R} = 64\) ([V2 paper](https://arxiv.org/abs/2405.04434), [V3 paper](https://arxiv.org/abs/2412.19437), matching `kv_lora_rank` and `qk_rope_head_dim` in the configs). Per token per layer that is \(512 + 64 = 576\) elements. Versus the MHA figure of 32768 elements, the element-count ratio is \(32768 / 576 \approx 56.9\). The paper's Table 1 states the cache is approximately \(\frac{9}{2} d_h l\) and equal to GQA with 2.25 groups, while quality is stronger than MHA.

The paper also notes that \(W^{UK}\) can be absorbed into the query projection and \(W^{UV}\) into the output projection, so inference need not materialize full keys and values.

```mermaid
flowchart TB
  h[Hidden state h_t] --> dkv[Down-project W_DKV]
  dkv --> ckv[Latent c_KV dim 512]
  h --> kr[RoPE key k_R dim 64]
  ckv --> cache[KV cache per token per layer]
  kr --> cache
  ckv --> uk[Up-project keys]
  ckv --> uv[Up-project values]
  h --> q[Queries with decoupled RoPE]
  uk --> attn[Attention]
  uv --> attn
  q --> attn
  kr --> attn
```

Query compression is a training-memory optimization. V2 and V3 set `q_lora_rank` to 1536. It does not reduce the KV cache ([DeepSeek-V2, arXiv:2405.04434](https://arxiv.org/abs/2405.04434)).

## Why this matters for serving

Decode reads the entire cached prefix for every new token, unless a later sparse method skips entries. Cache size sets:

- how many concurrent sequences fit in HBM,
- how expensive it is to persist prefixes for reuse,
- how much bandwidth a cache hit still costs when the prefix is loaded from host memory or SSD.

V2 reports a 93.3% KV cache reduction versus DeepSeek 67B and 5.76 times maximum generation throughput ([DeepSeek-V2, arXiv:2405.04434](https://arxiv.org/abs/2405.04434)). Those are the paper's comparisons, not a general MLA-versus-MHA law for every model.

FlashMLA is the production kernel line for this family. The 2025 Open Source Week note describes it as an MLA decoding kernel for Hopper, with paged KV cache block size 64 ([open-infra-index](https://github.com/deepseek-ai/open-infra-index)). The current FlashMLA README says the library now powers DeepSeek-V4.1 inference, including sparse prefill and decode with FP8 or FP4 KV cache, and that the 2026-09-30 release dropped Hopper and V3 / V3.2 / V4.0 support ([FlashMLA](https://github.com/deepseek-ai/FlashMLA)). Use the pinned older commit named in that README if you need the earlier kernels.

## V3.2: DSA on top of MLA

DeepSeek Sparse Attention keeps MLA's latent KV entries and stops attending to all of them. A lightning indexer scores preceding tokens. The query attends only to the top-k KV entries. Core attention complexity falls from \(O(L^2)\) to \(O(Lk)\). The indexer remains \(O(L^2)\) but is cheaper: few heads, ReLU, FP8 ([DeepSeek-V3.2, arXiv:2512.02556](https://arxiv.org/abs/2512.02556)).

DSA is instantiated in MLA MQA mode: one latent KV entry is shared across the query heads of a token. The paper sets \(k=2048\). The V3.2 config records `index_topk` 2048 ([V3.2 config](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/raw/main/config.json)).

DSA reduces compute. It does not, by itself, shrink the stored cache: unselected entries still have to exist so a later query can select them.

## V4: compress the sequence, then sparsify

V4 adds sequence compression before sparse selection ([DeepSeek-V4, arXiv:2606.19348](https://arxiv.org/abs/2606.19348)).

- CSA compresses every \(m\) tokens into one KV entry, with overlapping compression windows, then runs DSA over the compressed entries. A sliding window of uncompressed KV is kept for local detail.
- HCA compresses every \(m' \gg m\) tokens into one entry and attends densely over those heavily compressed entries, again plus a sliding window.

The V4-Flash config interleaves compression ratios 4 and 128 after two leading layers, with `index_topk` 512 and `sliding_window` 128 ([V4-Flash config](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/main/config.json)). KV storage uses BF16 for RoPE dimensions and FP8 for the rest. Indexer QK runs in FP4 / MXFP4 after quantization-aware training.

This is no longer the V2 MLA cache formula. The configs still carry latent-attention fields such as `q_lora_rank`, `head_dim` 512, and `num_key_value_heads` 1, but the cache length is now dominated by compression ratio, top-k, and the sliding window.

## V4.1 Flash: CSA2, cross-layer reuse, FP4 KV

V4.1 Flash drops the CSA / HCA hybrid and uses CSA2 ([arXiv:2609.19969](https://arxiv.org/abs/2609.19969)). Compression no longer overlaps adjacent windows. Indexer K is projected from main KV. Each CSA2 layer is statically one of:

- Full: compute main KV and indexer K, run the indexer, write fresh top-k indices.
- Reindex: reuse a previous layer's main KV and indexer K, rescore with this layer's indexer Q, write fresh indices.
- Reuse: reuse both the shared KV and the previous top-k indices.

From the paper and the 1214 config:

- Layers 0 and 1: sliding-window attention only (`compress_ratios` 0).
- Encoder layers 2 to 19: CSA2 with ratio 2. Groups of six: one Full layer, five Reuse layers.
- Decoder layers 20 to 39: CSA2 with ratio 1. First group: Full then three Reuse. Later groups: Reindex then three Reuse.
- `kv_source_layer_ids`: `[2, 8, 14, 20]`.
- `index_source_layer_ids`: `[2, 8, 14, 20, 24, 28, 32, 36]`.
- `index_topk` 512, `sliding_window` 128, indexer 32 heads by 128 dims.
- Hierarchical Sparse Indexer: layer 20 builds a candidate pool of up to 2048 blocks of 8 positions, at most 16384 candidates, used by later decoder indexers.

CED further changes decode versus prefill. Decoder global KV is projected from the last encoder hidden state, so prefill need not run a full decoder pass for every prompt token. Sliding-window KV remains layer-local.

Main KV is stored in FP4: E2M1 with one E4M3 scale per 16 channels. The paper says this follows NVFP4 but omits the second-level global scale. SWA KV stays FP8. Combined with CSA2, the paper reports 890 bytes of global KV cache per token.

```mermaid
flowchart TB
  prompt[Prompt tokens] --> enc[Causal encoder 20 layers]
  enc --> h20[Encoder final hidden state]
  h20 --> dkv[Decoder global KV projections]
  enc --> swa_e[Encoder SWA KV]
  dkv --> csa2[CSA2 Full / Reindex / Reuse]
  swa_e --> replay[SWA Bounded Replay]
  csa2 --> decode[Decoder layers]
  replay --> decode
  decode --> tok[Next token]
```

## Practical reading of `num_key_value_heads`

V3.2 sets `num_key_value_heads` to 128 and still shares one MLA latent across query heads in MQA mode. V4-Flash and V4.1 Flash set it to 1. The field describes cache layout in the config schema. It is not, by itself, a statement that the model uses ordinary MQA without compression or sparsity. Read it together with `kv_lora_rank` or `head_dim`, `index_topk`, and `compress_ratios`.
