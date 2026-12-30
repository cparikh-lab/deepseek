# MoE routing

Sources: [`config.json`](../data/sources/config.json), `Gate` and `MoE` in [`inference/model.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/inference/model.py), and [`data/param_summary.json`](../data/param_summary.json).

## Documented routing

Backbone layers:

- 384 routed experts
- 1 shared expert
- 6 routed experts per token
- score function `sqrtsoftplus`
- `topk_method=noaux_tc`
- `norm_topk_prob=true`
- `routed_scaling_factor=1.5`

DSpark layers use a separate pool: 128 routed experts, top-3, same shared-expert width.

The reference gate computes scores in FP32, applies `sqrt(softplus(score))`, adds a correction bias for selection only, then takes the unbiased scores of the selected experts. If `norm_topk_prob` and top-k > 1, weights are divided by their sum plus `1e-20`, then multiplied by 1.5.

Image-span tokens use a second bias tensor, `ffn.gate.bias_vl`. The reference comment names the training scheme `noaux_tc_for_vl`. Text and image tokens therefore do not share one correction bias.

There is no `n_group` or `topk_group` field. V3 grouped routing is not part of this config.

## Measured expert shapes

One backbone expert, from headers:

| Tensor | Stored dtype | Stored shape | Logical shape |
| --- | --- | --- | --- |
| `w1.weight` | I8 | `[2304, 2560]` | `[2304, 5120]` |
| `w2.weight` | I8 | `[5120, 1152]` | `[5120, 2304]` |
| `w3.weight` | I8 | `[2304, 2560]` | `[2304, 5120]` |

Logical parameters per expert: `3 * 5120 * 2304 = 35,389,440`.

Backbone routed experts: `40 * 384 * 35,389,440 = 543,581,798,400`.

Shared experts are FP8, not packed FP4. One shared expert has the same logical SwiGLU shape. Forty shared experts total 1,415,577,600 logical parameters.

## Active expert params

Derived, not profiled:

- decode routed experts: `6/384 * 543,581,798,400 = 8,493,465,600`
- plus shared experts: `1,415,577,600`
- DSpark, if drafting: `3/128 * 13,589,544,960 = 318,504,960` routed plus shared DSpark experts

Load-balancing loss coefficients, auxiliary-loss weights, and expert-capacity factors are undocumented in the released config and reference inference code. The checkpoint does ship the learned correction biases used at inference.
