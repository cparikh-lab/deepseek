# 05. Training efficiency

DeepSeek's public training story is co-design: architecture that reduces bytes and FLOPs, kernels that keep tensor cores busy, and parallelism that hides the all-to-all that MoE requires. This note records what the papers actually disclose, and where they stop.

## FP8 training in V3

DeepSeek-V3 trains with an FP8 mixed-precision framework and states that this was the first validation of FP8 training on a model of that scale ([DeepSeek-V3, arXiv:2412.19437](https://arxiv.org/abs/2412.19437)). The released V3 checkpoint is stored with FP8 weights, `fmt` `e4m3`, dynamic activations, and `weight_block_size` `[128, 128]` ([V3 config](https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json)).

FP8 here is a training and storage format. Master weights, optimizer state, and some accumulations remain higher precision in the usual mixed-precision pattern. The paper's efficiency claim is accelerated training and lower GPU memory, not that every tensor is FP8.

V3.2 adds `scale_fmt` `ue8m0` on the same 128 by 128 FP8 blocks ([V3.2 config](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/raw/main/config.json)).

## FP4 and MXFP4 from V4 onward

The V4 paper says routed expert parameters use FP4, and that post-training applies FP4 quantization-aware training to MoE expert weights and to the CSA indexer QK path ([DeepSeek-V4, arXiv:2606.19348](https://arxiv.org/abs/2606.19348)). It names the format MXFP4 and cites the OCP microscaling format. Index scores are further quantized from FP32 to BF16, with a reported 2 times speedup for the top-k selector and 99.7% recall of KV entries.

The V4-Flash config matches the storage claim: `expert_dtype` `fp4`, FP8 `e4m3` weights, blocks `[128, 128]`, `scale_fmt` `ue8m0` ([V4-Flash config](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/main/config.json)).

V4.1 Flash keeps FP4 experts and changes the FP8 block size to `[32, 32]` ([V4.1 Flash-1214 config](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/raw/main/config.json)). For the indexer, the paper says it adopts OCP MXFP4. For the main KV cache, it selects E2M1 with one E4M3 scale per 16 channels, following NVFP4 without the second-level global scale ([arXiv:2609.19969](https://arxiv.org/abs/2609.19969)). Those are related 4-bit formats, not one identical layout. Do not collapse them into a single "MXFP4 everywhere" statement.

The V4 paper notes that peak FLOPs for FP4 times FP8 currently match FP8 times FP8 on existing hardware, and that a theoretical future implementation could be more efficient. Treat FP4 expert weights today as a memory and bandwidth win first.

## DualPipe and communication overlap

Cross-node expert parallelism makes V3's compute-to-communication ratio about 1:1 ([DeepSeek-V3, arXiv:2412.19437](https://arxiv.org/abs/2412.19437)). DualPipe is the pipeline schedule that overlaps forward and backward computation with communication and reduces bubbles relative to 1F1B.

The DualPipe README gives the bubble formulas ([DualPipe](https://github.com/deepseek-ai/DualPipe)):

| Method | Bubble | Parameters per device | Activations per device |
| --- | --- | --- | --- |
| 1F1B | \((PP-1)(F+B)\) | \(1\times\) | \(PP\) |
| DualPipe | \((PP/2-1)(F\&B+B-3W)\) | \(2\times\) | \(PP+1\) |

DualPipe stores two copies of the parameters. DualPipeV is a V-shaped schedule derived by cutting DualPipe in half, credited in the README to Sea AI Lab.

V3 also implements custom cross-node all-to-all kernels that use IB and NVLink while limiting the SMs reserved for communication, and trains without tensor parallelism ([DeepSeek-V3, arXiv:2412.19437](https://arxiv.org/abs/2412.19437)). The cluster described in the paper is 2048 H800 GPUs, 8 GPUs per node on NVLink / NVSwitch, nodes connected by InfiniBand.

V4 keeps DualPipe and adjusts the overlapping scheme for mHC communication ([DeepSeek-V4, arXiv:2606.19348](https://arxiv.org/abs/2606.19348)). It also reports a fused MoE kernel that overlaps computation, communication, and memory access, later open-sourced as MegaMoE inside DeepGEMM.

## Other training-memory tactics that show up in the papers

From V3 ([arXiv:2412.19437](https://arxiv.org/abs/2412.19437)):

- Recompute RMSNorm and MLA up-projections in the backward pass.
- Avoid tensor parallelism by keeping the per-GPU memory footprint down.

From V4 ([arXiv:2606.19348](https://arxiv.org/abs/2606.19348)):

- Muon for most modules, AdamW for embeddings, the prediction head, norms, and mHC biases and gates.
- Hybrid ZeRO for Muon, because Muon needs the full gradient matrix.
- Tensor-level activation checkpointing.
- Two-stage contextual parallelism for compressed attention.
- Bitwise batch-invariant kernels so pretraining, post-training, and inference can match.

From V4.1 Flash ([arXiv:2609.19969](https://arxiv.org/abs/2609.19969)):

- Head-wise Muon for query and key weights.
- Sinkhorn-balanced momentum updates for Engram tables, token embeddings, and the prediction head.
- Sparse attention trained from scratch at sequence length 64K, with no dense warmup. Context extended to 1M at 34T tokens.

## Reported training cost, and the caveats

### DeepSeek-V3

The V3 paper reports ([arXiv:2412.19437](https://arxiv.org/abs/2412.19437), Table 1):

| Stage | H800 GPU hours | USD at $2 / GPU hour |
| --- | --- | --- |
| Pre-training | 2664K | $5.328M |
| Context extension | 119K | $0.238M |
| Post-training | 5K | $0.01M |
| Total | 2788K | $5.576M |

Caveats stated in the paper:

- The dollar figure assumes an H800 rental price of $2 per GPU hour. It is not an audited invoice.
- The hours cover the official training of DeepSeek-V3 only. Prior research, architecture ablations, and data experiments are excluded.
- Pretraining throughput is given as 180K H800 GPU hours per trillion tokens, or 3.7 days on 2048 H800 GPUs.

### DeepSeek-R1

The R1 paper reports incremental H800 hours on top of the V3 base ([arXiv:2501.12948](https://arxiv.org/abs/2501.12948), Table 7): 101K hours for R1-Zero, 5K for SFT data creation, 41K for R1, total 147K hours, $294K at the same $2 assumption. The same caveats apply: assumed rental price, incremental run, not full model development.

### DeepSeek-V2

The V2 paper reports a 42.5% training-cost reduction versus DeepSeek 67B ([arXiv:2405.04434](https://arxiv.org/abs/2405.04434)). It does not publish an H800-hour table of the V3 kind in the sections used for these notes.

### DeepSeek-V4 and V4.1 Flash

The V4 paper reports token counts: 32T tokens for V4-Flash and 33T for V4-Pro ([arXiv:2606.19348](https://arxiv.org/abs/2606.19348)). It does not report GPU hours, cluster size, or a dollar training cost.

The V4.1 Flash paper reports 45T multimodal tokens and a batch size of 100.6 million tokens ([arXiv:2609.19969](https://arxiv.org/abs/2609.19969)). It does not report GPU hours or a dollar training cost.

The 2026-12-14 API changelog says DeepSeek V4.1 Flash was jointly trained on NVIDIA and Ascend 950DT GPUs ([API changelog](https://api-docs.deepseek.com/updates/)). It does not give the split between those accelerators, the hours, or the cost.

Any V4 or V4.1 training-cost number that is not in those primary documents is an outside estimate. These notes do not use such estimates.

## Open-source training and kernel pieces

| Repo | Role in the training story |
| --- | --- |
| [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) | FP8 / FP4 / BF16 GEMMs, MoE layouts, later indexer scoring and MegaMoE |
| [DeepEP](https://github.com/deepseek-ai/DeepEP) | Expert-parallel dispatch and combine |
| [DualPipe](https://github.com/deepseek-ai/DualPipe) | Bidirectional pipeline schedule |
| [EPLB](https://github.com/deepseek-ai/EPLB) | Expert placement given load estimates |
| [3FS](https://github.com/deepseek-ai/3FS) | Checkpoint and data path on SSD plus RDMA |

Open Source Week dates and the Day 6 inference overview are indexed at [open-infra-index](https://github.com/deepseek-ai/open-infra-index).
