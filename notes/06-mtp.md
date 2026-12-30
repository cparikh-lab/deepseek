# DSpark draft layers

Sources: [`config.json`](../data/sources/config.json), `DSparkBlock` and `Transformer.forward_spec` in [`inference/model.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/inference/model.py), [`data/component_breakdown.csv`](../data/component_breakdown.csv), V4.1 paper section 2.4.3.

The config field is still named `num_nextn_predict_layers=3`. The paper says V4.1 omitted MTP during backbone pre-training and trained DSpark separately. The checkpoint stores the draft stack under `mtp.0`, `mtp.1`, and `mtp.2`.

## Measured size

| Component | Logical params | Storage |
| --- | --- | --- |
| DSpark routed experts | 13.590B | 6.795 GB packed |
| DSpark attention | 0.380B | 0.380 GB |
| DSpark shared experts | 0.106B | 0.106 GB |
| Markov and confidence heads | 0.145B | 0.211 GB |

Each DSpark expert has the same 35,389,440 logical parameters as a backbone expert. Three stages x 128 experts gives the 13.590B figure.

## How the reference code uses them

`dspark_target_layer_ids=[37, 38, 39]`. The backbone forward records the attention input of those layers, averaged over the four mHC streams.

`mtp.0` owns `main_proj` `[5120, 15360]`, which maps the concatenated 3 x 5120 hidden states to 5120.

Draft inputs are a block of `dspark_block_size=5`. Position 0 is the current token. The other four positions are filled with `dspark_noise_token_id=128799`, which the tokenizer maps to `<｜System｜>`.

DSpark attention is SWA only (`compress_ratio=0`). During prefill it only seeds the window cache. During decode it attends to the backbone window plus the draft block.

`mtp.2` owns the Markov head (`rank=256`) and a confidence head. The Markov head adds a bias to each draft position's logits from the previous drafted token.

The reference README says generation is plain autoregressive sampling. `forward_spec` exists, and the speculative loop is out of scope for that folder. Production speculative decoding is documented by the engines in Arc 2, not by a completed loop in `generate.py`.

SGLang's 1214 cookbook turns DSpark on with `--speculative-algorithm DSPARK --speculative-dspark-block-size 5`. vLLM's recipe describes DSpark as the speculative method for this checkpoint.
