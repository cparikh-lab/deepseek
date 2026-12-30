# DeepSeek study notes

Engineer-grade notes on DeepSeek models, training, and inference. Audience is software engineers with about five years of experience who want the serving stack, not a research survey. Claims cite a primary source inline: papers, Hugging Face `config.json` files, DeepSeek API docs, DeepSeek GitHub repos, or OpenRouter's State of AI 2026.

This repository is study notes. It is not an official DeepSeek project.

## Learning path

Read in this order. Each note assumes the previous ones.

1. [Foundations](notes/00-foundations.md): tokens, next-token prediction, the transformer block, attention, and why the KV cache grows.
2. [Lineage](notes/01-lineage.md): V2 through V4.1 Flash, dated, with what changed at each step.
3. [MoE](notes/02-moe.md): DeepSeekMoE, routing, auxiliary-loss-free load balancing, and the V4.1 Flash expert config.
4. [MLA and later attention](notes/03-mla.md): multi-head latent attention, KV cache math, and the V3.2 / V4 / V4.1 successors.
5. [MTP and speculative decoding](notes/04-mtp-and-speculative-decoding.md): multi-token prediction, then DSpark.
6. [Training efficiency](notes/05-training-efficiency.md): FP8, FP4 / MXFP4, DualPipe, communication overlap, and reported training cost with caveats.
7. [Reasoning and RL](notes/06-reasoning-rl.md): GRPO, R1-Zero versus R1, distillation.
8. [Serving and inference](notes/07-serving-and-inference.md): prefill versus decode, expert parallelism, disaggregation, context caching, open infra repos, self-hosting tiers.
9. [Inference economics](notes/08-inference-economics.md): OpenRouter token versus spend share, provider price spread, cache-hit versus miss pricing.

Reference:

- [Glossary](notes/glossary.md)
- [Reading list](notes/reading-list.md)
- [Labs](lab/README.md): experiments to run yourself. Result tables are empty on purpose.
- [Videos](videos/README.md): placeholder index for a later Manim series.

## Status

- [x] Foundations
- [x] Lineage, dated from API changelog, Hugging Face repo timestamps, and papers
- [x] MoE, including V4.1 Flash `config.json` expert counts
- [x] MLA and later attention (DSA, CSA / HCA, CSA2)
- [x] MTP and DSpark
- [x] Training efficiency, with V3 / R1 cost caveats and V4 / V4.1 cost gaps stated
- [x] Reasoning RL
- [x] Serving and inference
- [x] Inference economics from OpenRouter State of AI 2026 and current DeepSeek pricing
- [x] Glossary and reading list
- [x] Lab skeletons with empty result tables
- [ ] Lab measurements (run locally; do not invent numbers)
- [ ] Manim video series

## How I study

Read the paper section that names a mechanism, then open the matching `config.json` and confirm the integers. If a number is only in a blog, a secondary writeup, or this README's memory, it does not go in a note. When a paper and a later model card disagree, both are cited and the disagreement is left visible. Labs measure serving behavior; they do not replace the papers.

## License

Notes, diagrams, and other prose are licensed under [CC BY 4.0](LICENSE). Code under `lab/` is licensed under [MIT](LICENSE-MIT). The split keeps the notes shareable with attribution, and keeps the scripts usable under a standard software license.

Quoted numbers, model names, and short excerpts from DeepSeek, Hugging Face, and OpenRouter remain the property of those publishers. Cite them; do not treat this repo as a substitute for the primary documents.
