# Reading list

Ordered from basics to the current serving stack. Prefer the primary document over commentary.

## Basics

1. Vaswani et al., Attention Is All You Need. Background for the transformer block. Not a DeepSeek paper; read it only until attention, residuals, and the FFN are clear.
2. [DeepSeek-V2, arXiv:2405.04434](https://arxiv.org/abs/2405.04434). MLA and DeepSeekMoE in a production model. Read Sections 2.1 and 2.2 with the [V2 config](https://huggingface.co/deepseek-ai/DeepSeek-V2/raw/main/config.json) open.

## MoE and routing

3. [DeepSeekMoE, arXiv:2401.06066](https://arxiv.org/abs/2401.06066). Fine-grained experts, shared experts, and the original balance losses.
4. [Auxiliary-loss-free load balancing, arXiv:2408.15664](https://arxiv.org/abs/2408.15664). The bias-only routing rule used from V3 onward.
5. [DeepSeek-V3, arXiv:2412.19437](https://arxiv.org/abs/2412.19437). MLA plus MoE at 671B, MTP, FP8, DualPipe, and the prefill / decode deployment. Pair with the [V3 config](https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json).

## Reasoning

6. [DeepSeek-R1, arXiv:2501.12948](https://arxiv.org/abs/2501.12948). R1-Zero, R1, GRPO, and the distilled students.

## Sparse and compressed attention

7. [DeepSeek-V3.2, arXiv:2512.02556](https://arxiv.org/abs/2512.02556). DSA, lightning indexer, \(k=2048\), and the scaled RL notes.
8. [DeepSeek-V4, arXiv:2606.19348](https://arxiv.org/abs/2606.19348). CSA, HCA, mHC, Muon, FP4 / MXFP4 experts. Pair with the [V4-Flash config](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/main/config.json).
9. [DeepSeek-V4.1 Flash, arXiv:2609.19969](https://arxiv.org/abs/2609.19969). CED, CSA2, Engram, DSpark, FP4 KV, 890 bytes per token. Pair with the [V4.1 Flash-1214 config](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/raw/main/config.json) and the [model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).

## Systems

10. [open-infra-index](https://github.com/deepseek-ai/open-infra-index). Map of FlashMLA, DeepEP, DeepGEMM, DualPipe, EPLB, and 3FS.
11. [FlashMLA](https://github.com/deepseek-ai/FlashMLA), [DeepEP](https://github.com/deepseek-ai/DeepEP), [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM), [EPLB](https://github.com/deepseek-ai/EPLB), [3FS](https://github.com/deepseek-ai/3FS), [DualPipe](https://github.com/deepseek-ai/DualPipe). Read the READMEs after the matching paper section.
12. [DeepSeek API pricing](https://api-docs.deepseek.com/quick_start/pricing/) and [context caching](https://api-docs.deepseek.com/guides/kv_cache/).
13. [OpenRouter State of AI 2026](https://openrouter.ai/state-of-ai/2026). Token share, spend share, caching's role in the price decline, and provider spread.

## After the papers

Run the labs in [lab/README.md](../lab/README.md). The papers tell you what the system is designed to do. The labs tell you what a given provider actually does on your prompts.
