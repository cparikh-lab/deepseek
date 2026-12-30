# 02. Mixture of experts

DeepSeek does not use a single dense FFN per layer. From V2 onward, most FFN layers are DeepSeekMoE: a small set of shared experts that every token uses, plus a large set of fine-grained routed experts of which each token activates a few ([DeepSeekMoE, arXiv:2401.06066](https://arxiv.org/abs/2401.06066), [DeepSeek-V2, arXiv:2405.04434](https://arxiv.org/abs/2405.04434)).

## Why MoE at all

A dense FFN applies the same weights to every token. An MoE FFN stores many expert FFNs and routes each token to a subset. Total parameters can grow without a matching increase in FLOPs per token. The V2 paper states the serving implication: sparse computation is how DeepSeek trains a strong model at lower cost than a dense model of similar quality ([DeepSeek-V2, arXiv:2405.04434](https://arxiv.org/abs/2405.04434)).

The cost that comes back at serving time is communication. With expert parallelism, routed experts live on different GPUs. Each token must be dispatched to the GPUs that hold its chosen experts and the results combined back. DeepEP exists to make that all-to-all cheap ([DeepEP](https://github.com/deepseek-ai/DeepEP)). See [07-serving-and-inference.md](07-serving-and-inference.md).

## Fine-grained experts and shared experts

The DeepSeekMoE paper names two strategies ([arXiv:2401.06066](https://arxiv.org/abs/2401.06066)):

1. Fine-grained expert segmentation: split experts into more, smaller experts and activate more of them, so combinations are more flexible and experts can specialize.
2. Shared expert isolation: keep \(K_s\) experts always on, so common knowledge is not redundantly stored in every routed expert.

V2 instantiates this as 2 shared experts and 160 routed experts, activating 6 routed experts per token, with expert intermediate size 1536 ([DeepSeek-V2, arXiv:2405.04434](https://arxiv.org/abs/2405.04434), [V2 config](https://huggingface.co/deepseek-ai/DeepSeek-V2/raw/main/config.json)). V3 moves to 1 shared expert, 256 routed experts, and 8 routed experts per token ([DeepSeek-V3, arXiv:2412.19437](https://arxiv.org/abs/2412.19437)).

## Routing

For token \(t\) and routed expert \(i\), the router computes an affinity \(s_{i,t}\). Top-k selection picks the experts. The layer output is the shared-expert output plus a weighted sum of the selected routed experts.

Scoring functions changed across generations:

| Model | `scoring_func` | `topk_method` | Source |
| --- | --- | --- | --- |
| V2 | `softmax` | `group_limited_greedy` | [V2 config](https://huggingface.co/deepseek-ai/DeepSeek-V2/raw/main/config.json) |
| V3 / R1 / V3.2 | `sigmoid` | `noaux_tc` | [V3 config](https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json) |
| V4-Flash / V4.1 Flash | `sqrtsoftplus` | `noaux_tc` | [V4-Flash config](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/main/config.json), [V4.1 Flash-1214 config](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/raw/main/config.json) |

The V4 paper says the affinity activation changed from sigmoid to \(\operatorname{Sqrt}(\operatorname{Softplus}(\cdot))\) ([DeepSeek-V4, arXiv:2606.19348](https://arxiv.org/abs/2606.19348)). V4 also replaces the dense FFN layers in the first blocks with MoE layers that use hash routing: the target experts are a hash of the input token id.

V2 and V3 constrain how many nodes a token's experts may span. V2 uses device-limited routing ([DeepSeek-V2, arXiv:2405.04434](https://arxiv.org/abs/2405.04434)). V3 ensures each token is sent to at most 4 nodes ([DeepSeek-V3, arXiv:2412.19437](https://arxiv.org/abs/2412.19437)). The V4 paper says that constraint on the number of routing target nodes was removed ([DeepSeek-V4, arXiv:2606.19348](https://arxiv.org/abs/2606.19348)).

```mermaid
flowchart LR
  token[Token hidden state] --> router[Router affinities]
  router --> bias[Add expert bias for selection only]
  bias --> topk[Top-k routed experts]
  token --> shared[Shared expert]
  topk --> experts[Selected expert FFNs]
  shared --> combine[Weighted sum]
  experts --> combine
  combine --> out[MoE output]
```

## Load balancing

Unbalanced experts cause routing collapse and, under expert parallelism, idle GPUs. The original DeepSeekMoE paper uses expert-level and device-level auxiliary losses ([arXiv:2401.06066](https://arxiv.org/abs/2401.06066)). V2 still uses an auxiliary loss (`aux_loss_alpha` 0.001).

The auxiliary-loss-free paper argues that a large balance loss injects interference gradients and hurts quality ([arXiv:2408.15664](https://arxiv.org/abs/2408.15664)). Loss-Free Balancing adds a per-expert bias \(b_i\) to the affinity **only for top-k selection**. The bias is not added to the gate values that weight expert outputs. After each batch, biases of overloaded experts decrease and biases of underloaded experts increase. The V3 paper adopts this strategy and keeps a small sequence-wise balance loss to prevent extreme imbalance inside one sequence ([DeepSeek-V3, arXiv:2412.19437](https://arxiv.org/abs/2412.19437)).

V4 keeps auxiliary-loss-free balancing plus a slight sequence-wise balance loss ([DeepSeek-V4, arXiv:2606.19348](https://arxiv.org/abs/2606.19348)). V4.1 Flash extends the method to multimodal training: separate correction biases for text tokens and image tokens, updated independently, while the original routing scores still weight the expert outputs ([arXiv:2609.19969](https://arxiv.org/abs/2609.19969)). The V4.1 training setup sets bias update speed 0.001 and sequence-level balance loss weight 0.0001.

Inference load balance is a different problem. Training can keep experts statistically even. A live traffic mix can still overload a few experts. V3 serving duplicates heavy experts and periodically recomputes placement. EPLB is the open-sourced packer for that plan ([EPLB](https://github.com/deepseek-ai/EPLB)).

## V4.1 Flash expert config

From [DeepSeek-V4.1-Flash-1214 `config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/raw/main/config.json) and the paper's model-setup section ([arXiv:2609.19969](https://arxiv.org/abs/2609.19969)):

| Field | Value |
| --- | --- |
| `n_routed_experts` | 384 |
| `n_shared_experts` | 1 |
| `num_experts_per_tok` | 6 |
| `moe_intermediate_size` | 2304 |
| `scoring_func` | `sqrtsoftplus` |
| `topk_method` | `noaux_tc` |
| `norm_topk_prob` | true |
| `routed_scaling_factor` | 1.5 |
| `hidden_size` | 5120 |
| `num_hidden_layers` | 40 |

The paper states the same routed / shared / active counts: 1 shared expert and 384 routed experts, 6 routed experts activated per token, expert intermediate dimension 2304.

DSpark, the speculative module, has its own MoE fields in the same config: `dspark_n_routed_experts` 128 and `dspark_num_experts_per_tok` 3. Those are not the backbone expert counts.

Quantization on the released checkpoint: `quant_method` `fp8`, `expert_dtype` `fp4`, `weight_block_size` `[32, 32]`, `scale_fmt` `ue8m0`. V4-Flash used FP8 blocks of `[128, 128]` and also `expert_dtype` `fp4`.

## Activated parameters versus expert counts

Expert counts do not by themselves give activated parameter counts. V3 publishes 37B activated of 671B total ([arXiv:2412.19437](https://arxiv.org/abs/2412.19437)). V4.1 Flash publishes 8B activated in prefill and 16B in decode, with 552B backbone parameters ([arXiv:2609.19969](https://arxiv.org/abs/2609.19969)). The prefill / decode split is a CED effect, not a change in `num_experts_per_tok`. During prefill, most prompt tokens skip full decoder computation, so fewer backbone parameters participate.

## Serving consequence

Decode on a large MoE is often limited by expert-weight loads and all-to-all latency, not by dense GEMM peak. That is why V3 decode places one expert per GPU at EP320, and why DeepEP ships a low-latency decode path separate from the high-throughput prefill path ([DeepSeek-V3, arXiv:2412.19437](https://arxiv.org/abs/2412.19437), [DeepEP](https://github.com/deepseek-ai/DeepEP)).
