# Open questions

Items below are undocumented or only partly documented in the primary sources used by this teardown.

1. `generation_config.json` is absent. Default sampling is stated on the model card, not in a generation config file.
2. Training recipe for the 1214 weight update is unpublished. The card reports benchmark deltas and parallel tool calling. It does not publish an ablation that isolates parallel tool calling from the weight change.
3. Exact mapping from the paper's 552B backbone / 8B prefill / 16B decode figures to a tensor-accounting convention is unpublished. This repo's derived counts are in [`data/param_summary.json`](../data/param_summary.json).
4. Load-balancing loss weights, expert capacity factors, and the training form of `noaux_tc` are not in the inference config.
5. Production CED prefill, SWA Bounded Replay, and Engram RDMA prefetch are described in the paper. The reference `inference/` folder does not implement the full serving schedule.
6. DSpark acceptance rates for 1214 are unpublished in the model card.
7. `tokenizer_config.json` pad token and config `pad_token_id` disagree, as noted in [notes/08-tokenizer-and-chat-template.md](08-tokenizer-and-chat-template.md).
8. OpenRouter `quantization=unknown` on 30 of 72 endpoints for 1214. Those providers did not report a precision.
9. OpenRouter endpoints API returned null `latency_last_30m` and `throughput_last_30m` at fetch time. Page p50 stats were used instead. One endpoint, `fireworks/spot/flex`, had no page p50.
10. Per-provider hardware, batching policy, and kernel stack are not in the OpenRouter endpoints payload.
11. No public 1214 hardware run is claimed by the vLLM recipe or the SGLang cookbook pages cited here. Both say 1214 support is based on the shared config, with earlier measurements on prior checkpoints.
12. State of AI 2026 covers traffic through November 2026, before the 14 December 1214 release. Its V4.1 Flash figures are about earlier snapshots, mainly 1017.
13. Whether 1214 Engram tables or expert hashes differ from 1017 can be checked by comparing headers. This teardown measured 1214 only.
14. Ascend 950DT training use is stated in the DeepSeek changelog. A public 1214 training-cluster inventory is not.
