# Glossary

Terms as used in these notes. Each entry points at the primary source that defines the DeepSeek usage.

**Activated parameters.** Parameters that participate in the forward pass for a token. V3: 37B of 671B ([arXiv:2412.19437](https://arxiv.org/abs/2412.19437)). V4.1 Flash: 8B in prefill, 16B in decode, of 552B backbone ([arXiv:2609.19969](https://arxiv.org/abs/2609.19969)).

**Auxiliary-loss-free load balancing.** Per-expert bias added only for top-k selection, updated from recent load, without a balance loss in the gradient ([arXiv:2408.15664](https://arxiv.org/abs/2408.15664)). Config name: `noaux_tc`.

**CED.** Causal Encoder-Decoder. V4.1 Flash splits 40 layers into a 20-layer causal encoder and a 20-layer decoder. Decoder global KV is projected from the last encoder hidden state ([arXiv:2609.19969](https://arxiv.org/abs/2609.19969)).

**Context cache hit.** A reused prompt prefix billed at the cache-hit input price. DeepSeek reports `prompt_cache_hit_tokens` ([caching docs](https://api-docs.deepseek.com/guides/kv_cache/)).

**CSA.** Compressed Sparse Attention. V4 compresses KV along the sequence, then applies DSA ([arXiv:2606.19348](https://arxiv.org/abs/2606.19348)).

**CSA2.** V4.1 successor to CSA. Cross-layer sharing of main KV, indexer K, and optionally top-k indices. Modes: Full, Reindex, Reuse ([arXiv:2609.19969](https://arxiv.org/abs/2609.19969)).

**Decode.** Autoregressive generation after the prompt has been processed. Usually latency-sensitive and cache-read heavy.

**DeepSeekMoE.** Fine-grained routed experts plus shared experts ([arXiv:2401.06066](https://arxiv.org/abs/2401.06066)).

**DSA.** DeepSeek Sparse Attention. Lightning indexer plus top-k KV selection. V3.2 uses \(k=2048\) ([arXiv:2512.02556](https://arxiv.org/abs/2512.02556)).

**DSpark.** V4.1 speculative decoding: semi-autoregressive drafts and confidence-scheduled verification ([arXiv:2609.19969](https://arxiv.org/abs/2609.19969)).

**DualPipe.** Bidirectional pipeline parallelism used in V3 training ([arXiv:2412.19437](https://arxiv.org/abs/2412.19437), [DualPipe](https://github.com/deepseek-ai/DualPipe)).

**Engram.** V4.1 conditional memory: 196B parameters, sparsely looked up from n-gram hashes ([arXiv:2609.19969](https://arxiv.org/abs/2609.19969)).

**EP.** Expert parallelism. Experts sharded across GPUs; tokens dispatched and combined by all-to-all.

**FP8.** 8-bit floating point. V3 training and released weights use E4M3 with 128 by 128 blocks ([V3 config](https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json)).

**GRPO.** Group Relative Policy Optimization. RL without a critic network; advantages are group-normalized rewards ([arXiv:2501.12948](https://arxiv.org/abs/2501.12948)).

**HCA.** Heavily Compressed Attention. V4 compresses many tokens into one KV entry and attends densely over those entries ([arXiv:2606.19348](https://arxiv.org/abs/2606.19348)).

**KV cache.** Stored keys and values, or their compressed substitutes, so decode does not recompute the prefix.

**Lightning indexer.** Cheap scorer that selects which KV entries sparse attention will read ([arXiv:2512.02556](https://arxiv.org/abs/2512.02556)).

**mHC.** Manifold-Constrained Hyper-Connections. Residual streams mixed by a doubly stochastic matrix ([arXiv:2606.19348](https://arxiv.org/abs/2606.19348)).

**MLA.** Multi-head Latent Attention. Cache a joint KV latent plus a decoupled RoPE key ([arXiv:2405.04434](https://arxiv.org/abs/2405.04434)).

**MTP.** Multi-Token Prediction. Sequential extra-token prediction used as a V3 training objective ([arXiv:2412.19437](https://arxiv.org/abs/2412.19437)).

**MXFP4.** OCP microscaling FP4. Named by the V4 paper for expert weights and indexer QK ([arXiv:2606.19348](https://arxiv.org/abs/2606.19348)). V4.1 uses MXFP4 for the indexer and a related E2M1 layout for main KV ([arXiv:2609.19969](https://arxiv.org/abs/2609.19969)).

**Prefill.** Parallel processing of the prompt that writes the cache.

**SWA.** Sliding-window attention. V4 and V4.1 keep a local window, size 128 in the public configs, beside the global compressed path.

**TTFT.** Time to first token. Prefill latency plus queueing, as seen by the client.
