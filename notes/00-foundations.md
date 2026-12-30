# 00. Foundations

This note is the vocabulary for everything after it. DeepSeek-specific architecture starts in [01-lineage.md](01-lineage.md). The goal here is the serving-relevant mechanics: what a token is, what the model actually computes, and why decode is usually memory-bound.

## Tokens and next-token prediction

A causal language model does not emit words. It emits token ids from a fixed vocabulary. DeepSeek-V2 used a byte-level BPE vocabulary of size 102400 ([DeepSeek-V2 `config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V2/raw/main/config.json)). From DeepSeek-V3 onward the public configs use `vocab_size` 129280, including V3, R1, V3.2, V4-Flash, and V4.1 Flash ([V3 config](https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json), [V4.1 Flash-1214 config](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/raw/main/config.json)).

Training is next-token prediction. Given tokens \(t_1,\ldots,t_T\), the model produces a distribution over the vocabulary at each position and is scored by cross-entropy against the true next token. DeepSeek-V3 states the same objective and then adds a multi-token prediction loss on top of it ([DeepSeek-V3, arXiv:2412.19437](https://arxiv.org/abs/2412.19437)). Inference is the same loop run autoregressively: sample or greedily pick one token, append it, repeat.

The DeepSeek API prices usage per million tokens and describes a token as the smallest unit of text the model recognizes ([Models and Pricing](https://api-docs.deepseek.com/quick_start/pricing/)). Billing token counts come from the API `usage` object, not from a local word count.

## The transformer block

A decoder-only transformer stacks identical blocks. Each block has two residual sublayers:

1. Attention, which mixes information across positions.
2. A feed-forward network (FFN), which transforms each position independently.

DeepSeek-V2 keeps this skeleton and replaces the two expensive pieces: attention becomes Multi-head Latent Attention (MLA), and the FFN becomes DeepSeekMoE except in the first layer ([DeepSeek-V2, arXiv:2405.04434](https://arxiv.org/abs/2405.04434)). Later models keep the same split. V4.1 Flash still uses DeepSeekMoE in every feed-forward layer ([DeepSeek-V4.1 Flash, arXiv:2609.19969](https://arxiv.org/abs/2609.19969)).

Normalization in these models is RMSNorm. The V3 paper follows V2 on unspecified details such as normalization and the FFN activation ([DeepSeek-V3, arXiv:2412.19437](https://arxiv.org/abs/2412.19437)). V4.1 Flash configs set `hidden_act` to `silu` and `rms_norm_eps` to `1e-20` ([V4.1 Flash-1214 config](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/raw/main/config.json)).

## Attention, written for serving

Standard multi-head attention (MHA) maps each token hidden state \(\mathbf{h}_t\) to queries, keys, and values. For head \(i\):

\[
\mathbf{q}_{t,i}=W^Q_i\mathbf{h}_t,\quad
\mathbf{k}_{t,i}=W^K_i\mathbf{h}_t,\quad
\mathbf{v}_{t,i}=W^V_i\mathbf{h}_t.
\]

The attention output at position \(t\) is a softmax-weighted sum of values at positions \(s\le t\). Causality is the mask: position \(t\) may not read the future.

The V2 paper writes the inference consequence directly. During generation, keys and values of previous tokens must be cached. MHA therefore stores \(2 n_h d_h l\) elements per token, where \(n_h\) is the number of heads, \(d_h\) is the per-head dimension, and \(l\) is the number of layers ([DeepSeek-V2, arXiv:2405.04434](https://arxiv.org/abs/2405.04434), Section 2.1). That store is the KV cache.

Grouped-query attention (GQA) and multi-query attention (MQA) shrink the cache by sharing keys and values across query heads. The V2 paper reports that those methods reduce cache size and lose quality relative to MHA, which is the motivation for MLA ([DeepSeek-V2, arXiv:2405.04434](https://arxiv.org/abs/2405.04434)). MLA is covered in [03-mla.md](03-mla.md).

## Why the KV cache grows

The cache is append-only along the sequence. After prefill of \(N\) tokens, each layer holds keys and values for those \(N\) positions. Each decode step appends one more position. Memory therefore scales as:

\[
\text{KV bytes} \propto N \times L \times (\text{elements cached per token per layer}) \times (\text{bytes per element}).
\]

Three independent levers appear in the DeepSeek papers:

| Lever | What it reduces | Where it appears |
| --- | --- | --- |
| Fewer cached elements per token | Width of the cache | MLA in V2 / V3 ([arXiv:2405.04434](https://arxiv.org/abs/2405.04434)) |
| Fewer sequence entries | Length of the cache | CSA / HCA in V4 ([arXiv:2606.19348](https://arxiv.org/abs/2606.19348)); CSA2 in V4.1 ([arXiv:2609.19969](https://arxiv.org/abs/2609.19969)) |
| Fewer bytes per element | Precision of the cache | FP8 KV in V4; FP4 main KV in V4.1 ([arXiv:2606.19348](https://arxiv.org/abs/2606.19348), [arXiv:2609.19969](https://arxiv.org/abs/2609.19969)) |

V4.1 Flash reports a global KV cache footprint of 890 bytes per token, about one quarter of DeepSeek-V4-Flash ([arXiv:2609.19969](https://arxiv.org/abs/2609.19969)). That figure is a measured serving footprint from the paper, not a number derived in this note.

## Prefill versus decode, as a preview

Prefill processes the prompt in parallel and writes the cache. Decode generates one token at a time and reads the cache. The V3 report deploys the two stages separately because their bottlenecks differ: prefill wants throughput and large expert batches; decode wants latency and low-latency all-to-all ([DeepSeek-V3, arXiv:2412.19437](https://arxiv.org/abs/2412.19437), Section 3.4). Details are in [07-serving-and-inference.md](07-serving-and-inference.md).

Agent workloads make the distinction economic. OpenRouter reports that in October 2026 the average agentic request carried 86,200 tokens, versus about 3,500 for keys classified as human, and that input tokens were 99% of agentic usage that month ([OpenRouter State of AI 2026](https://openrouter.ai/state-of-ai/2026)). A cache miss on a long prefix is a prefill bill. A cache hit is a cheaper reread. Pricing is in [08-inference-economics.md](08-inference-economics.md).

## What this note deliberately skips

Sampling, RoPE, and tokenizer training are real, but they are not the DeepSeek-specific bottlenecks. RoPE returns in the MLA note because DeepSeek decouples a RoPE key from the compressed latent ([DeepSeek-V2, arXiv:2405.04434](https://arxiv.org/abs/2405.04434)). Speculative decoding returns in [04-mtp-and-speculative-decoding.md](04-mtp-and-speculative-decoding.md).
