# 06. Reasoning and reinforcement learning

DeepSeek-R1 is the public reasoning result. The algorithm is GRPO. The backbone is DeepSeek-V3. Later models keep GRPO and change the surrounding recipe: specialist distillation in V3.2 and V4, then SFT, RL, and on-policy distillation in V4.1 Flash.

## GRPO in one page

GRPO was introduced in DeepSeekMath and reused for R1 ([DeepSeek-R1, arXiv:2501.12948](https://arxiv.org/abs/2501.12948)). For each question \(q\), the old policy samples a group of \(G\) outputs. The advantage of output \(i\) is its reward, normalized by the group's mean and standard deviation. There is no separate value network of the PPO kind. A KL penalty against a reference policy remains.

R1-Zero settings from the paper:

- learning rate \(3 \times 10^{-6}\)
- KL coefficient 0.001
- sampling temperature 1
- \(G=16\) outputs per question
- max length 32768 tokens before step 8.2k, then 65536
- 32 questions per step, batch size 512
- reference model replaced every 400 steps
- 10400 steps, 1.6 epochs

The point of GRPO for serving engineers is operational: RL rollouts are long decode jobs. V3.2 and V4 spend substantial engineering on preemptible rollout services and KV cache persistence for unfinished generations ([DeepSeek-V3.2, arXiv:2512.02556](https://arxiv.org/abs/2512.02556), [DeepSeek-V4, arXiv:2606.19348](https://arxiv.org/abs/2606.19348)).

## R1-Zero: RL without SFT

DeepSeek-R1-Zero starts from DeepSeek-V3-Base and applies GRPO with rule-based rewards only ([DeepSeek-R1, arXiv:2501.12948](https://arxiv.org/abs/2501.12948)). There is no supervised fine-tuning stage before RL. The template asks for a reasoning process, then a final answer.

Rewards:

- Accuracy rewards, checked by rules: boxed math answers, or a compiler against test cases for code.
- Format rewards that require the reasoning to sit inside designated tags.

The paper explicitly avoids neural reward models on these reasoning tasks, citing reward hacking.

Reported AIME 2024 movement during training: pass@1 from 15.6% to 77.9%, and 86.7% with self-consistency over 16 samples. Average response length grows during RL. The paper describes an "aha moment" in an intermediate checkpoint, marked by more frequent self-correction.

R1-Zero's failures are also in the paper: poor readability, language mixing, and weak performance outside the reasoning RL distribution.

## R1: cold start, RL, rejection sampling, second RL

DeepSeek-R1 keeps the reasoning capability and repairs the R1-Zero failures ([DeepSeek-R1, arXiv:2501.12948](https://arxiv.org/abs/2501.12948)):

1. Cold-start SFT on thousands of readable long-CoT examples.
2. Reasoning RL with GRPO, plus a language-consistency reward.
3. Rejection sampling and SFT on about 800K examples, mixing reasoning and non-reasoning data.
4. A second RL stage for helpfulness and harmlessness, using reward models on general data.

R1 is therefore not "pure RL". R1-Zero is the pure-RL ablation. R1 is a multi-stage pipeline.

The released R1 weights use the V3 architecture config ([R1 config](https://huggingface.co/deepseek-ai/DeepSeek-R1/raw/main/config.json)). Serving R1 is serving a V3-shaped MoE with a reasoning chat template, not a different attention or expert layout.

## Distillation

The R1 paper distills R1 traces into smaller dense students by SFT, without a student RL stage ([DeepSeek-R1, arXiv:2501.12948](https://arxiv.org/abs/2501.12948)):

| Student | Base |
| --- | --- |
| DeepSeek-R1-Distill-Qwen-1.5B | Qwen2.5-Math-1.5B |
| DeepSeek-R1-Distill-Qwen-7B | Qwen2.5-Math-7B |
| DeepSeek-R1-Distill-Qwen-14B | Qwen2.5-14B |
| DeepSeek-R1-Distill-Qwen-32B | Qwen2.5-32B |
| DeepSeek-R1-Distill-Llama-8B | Llama-3.1-8B |
| DeepSeek-R1-Distill-Llama-70B | Llama-3.3-70B-Instruct |

The paper's comparison on the 32B student is the one to remember for self-hosting: Distill-Qwen-32B beats a Qwen2.5-32B model trained with large-scale RL from the base, which the paper calls Qwen2.5-32B-Zero. Distillation of long traces was stronger than applying the R1 RL recipe directly to the small model.

These students are the practical "run it on one machine" tier. They are not DeepSeekMoE models.

## After R1

V3 post-training distilled reasoning from the R1 series into the V3 chat model ([DeepSeek-V3, arXiv:2412.19437](https://arxiv.org/abs/2412.19437)).

V3.2 post-training trains domain specialists with large-scale RL, distills their data into one model, then continues mixed RL with GRPO ([DeepSeek-V3.2, arXiv:2512.02556](https://arxiv.org/abs/2512.02556)). The paper says the post-training budget exceeded 10% of pretraining cost. It also documents MoE-specific RL stability tricks: keep the sampled expert routing paths during training, and keep top-p / top-k sampling masks.

V4 uses the same two-stage shape: domain experts via SFT then GRPO, then on-policy distillation into one model ([DeepSeek-V4, arXiv:2606.19348](https://arxiv.org/abs/2606.19348)).

V4.1 Flash says post-training follows SFT, then RL, then on-policy distillation, with no algorithmic change versus the V4 recipe. The claimed changes are in the data pipeline: automated agent tasks and environments, and scaled rollouts ([arXiv:2609.19969](https://arxiv.org/abs/2609.19969)). Reasoning effort on the API is a continuous integer from 1 to 100 ([HF card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)).

## Serving implication

Reasoning models spend output tokens on hidden or tagged chains of thought. OpenRouter reports that reasoning accounted for 59% of agentic output tokens in October 2026 ([State of AI 2026](https://openrouter.ai/state-of-ai/2026)). Output tokens are priced well above cached input on the DeepSeek API ([pricing](https://api-docs.deepseek.com/quick_start/pricing/)). Effort settings, max tokens, and whether thinking is enabled are cost controls, not only quality controls.
