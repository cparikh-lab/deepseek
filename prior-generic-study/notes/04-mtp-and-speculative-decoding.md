# 04. MTP and speculative decoding

Two different ideas share this note. Multi-token prediction (MTP) is a training objective that can later be reused as a draft model. Speculative decoding is an inference algorithm that proposes several tokens and verifies them with the main model. DeepSeek-V3 trained MTP modules. DeepSeek-V4.1 Flash omitted MTP during backbone pretraining and trained a separate DSpark drafter.

## Speculative decoding, the serving view

Autoregressive decode is serial: one forward pass per token. Speculative decoding uses a cheap drafter to propose a short continuation, then runs the target model on that continuation in one parallel verification pass. Accepted prefixes are kept. The first rejected token is replaced by the target model's token. If the drafter is accurate, several tokens are committed per target pass.

The V3 paper cites speculative decoding as a use of the MTP modules, while stating that the main purpose of MTP in V3 was training quality ([DeepSeek-V3, arXiv:2412.19437](https://arxiv.org/abs/2412.19437)).

## MTP in DeepSeek-V3

Gloeckle et al. predicted extra future tokens with independent heads. V3 instead uses \(D\) sequential MTP modules and keeps the causal chain at each depth ([DeepSeek-V3, arXiv:2412.19437](https://arxiv.org/abs/2412.19437)).

For token \(t_i\) at depth \(k\):

1. Take the previous-depth representation \(\mathbf{h}_i^{k-1}\) and the embedding of token \(t_{i+k}\).
2. Concatenate, project with \(M_k\), and run a transformer block.
3. Apply the shared output head to predict the token at depth \(k\).

The MTP loss is the average cross-entropy across depths, scaled by \(\lambda\), and added to the main next-token loss. Embedding and output head are shared with the main model.

V3 sets \(D=1\): besides the next token, each position predicts one additional token. The config field is `num_nextn_predict_layers`: 1 ([V3 config](https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json)).

At inference the MTP modules can be discarded. The main model still runs. They can also be kept and used as a speculative drafter.

The paper's claim for MTP is training-side: denser supervision, and representations that plan further ahead. It does not publish a V3 production acceptance rate for MTP speculative decoding.

## V4 keeps the V3 MTP configuration

The V4 paper says the MTP configuration remains identical to DeepSeek-V3 ([DeepSeek-V4, arXiv:2606.19348](https://arxiv.org/abs/2606.19348)). The V4-Flash config still has `num_nextn_predict_layers`: 1 ([V4-Flash config](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/main/config.json)).

## V4.1 Flash: no backbone MTP, DSpark instead

The V4.1 Flash paper says the MTP module is omitted during backbone pretraining, and DSpark is trained separately afterward for speculative decoding ([arXiv:2609.19969](https://arxiv.org/abs/2609.19969)). The model card describes DSpark as semi-autoregressive draft generation with confidence-scheduled verification ([HF card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)).

The 1214 config still contains next-n and DSpark fields ([V4.1 Flash-1214 config](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/raw/main/config.json)):

| Field | Value |
| --- | --- |
| `num_nextn_predict_layers` | 3 |
| `dspark_block_size` | 5 |
| `dspark_noise_token_id` | 128799 |
| `dspark_target_layer_ids` | `[37, 38, 39]` |
| `dspark_markov_rank` | 256 |
| `dspark_n_routed_experts` | 128 |
| `dspark_num_experts_per_tok` | 3 |

`compress_ratios` has 43 entries for a 40-layer backbone. The last three entries are 0. That matches three extra next-n / draft layers in the config, not three extra backbone layers. The paper's layer count remains 40.

The official minimal inference README says generation in that reference code is plain autoregressive sampling, while the model code includes the DSpark forward path ([inference README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/inference/README.md)). Production speculative decoding is a serving-stack concern, not something the reference `generate.py` claims to demonstrate.

## What to measure if you serve with speculation

These notes do not report acceptance rates. If you enable a speculative path in vLLM, SGLang, or a DeepSeek kernel stack, measure:

- draft length and accepted tokens per target step,
- time to first token, which speculation does not remove,
- output tokens per second after the first token,
- whether verification changes the output distribution relative to plain decode at the same sampling parameters.

Leave the lab tables empty until those measurements exist. See [lab/README.md](../lab/README.md).
