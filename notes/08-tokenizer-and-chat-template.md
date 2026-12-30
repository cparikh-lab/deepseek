# Tokenizer and chat template

Sources: [`data/tokenizer_stats.json`](../data/tokenizer_stats.json), [`data/special_tokens.csv`](../data/special_tokens.csv), [`data/sources/tokenizer_config.json`](../data/sources/tokenizer_config.json), [`data/sources/chat_template.jinja`](../data/sources/chat_template.jinja), [`encoding/README.md`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/encoding/README.md). Script: [`lab/teardown/tokenizer_stats.py`](../lab/teardown/tokenizer_stats.py).

## Vocab

| Quantity | Value |
| --- | --- |
| BPE vocab entries | 128,000 |
| Added tokens | 1,283 |
| Union of ids | 129,280 |
| Max id | 129,279 |
| Missing ids | none |
| Config `vocab_size` | 129,280 |
| `tokenizer_class` | `PreTrainedTokenizerFast` |
| `model_max_length` | 1,048,576 |

`tokenizer_config.json` sets `pad_token` to `<｜end▁of▁sentence｜>`, while config `pad_token_id=2` is `<｜▁pad▁｜>`. Both facts are in the released files.

## Tokens that the template actually uses

| Id | Token |
| --- | --- |
| 0 | `<｜begin▁of▁sentence｜>` |
| 1 | `<｜end▁of▁sentence｜>` |
| 2 | `<｜▁pad▁｜>` |
| 128799 | `<｜System｜>` |
| 128803 | `<｜User｜>` |
| 128804 | `<｜Assistant｜>` |
| 128821 | `<think>` |
| 128822 | `</think>` |
| 128825 | `｜DSML｜` |
| 128828 | `<｜latest_reminder｜>` |
| 129264 | `<｜deepseek_image｜>` |

`dspark_noise_token_id=128799` is the System token, not a dedicated noise token.

## Encoding rules

The model card says `encoding/encoding.py` is authoritative and `chat_template.jinja` is reference-only.

V4.1 changes listed by `encoding/README.md`:

1. DSML tags use a leading space: `<｜DSML｜ calls>`, `<｜DSML｜ invoke>`, `<｜DSML｜ parameter>`.
2. Reasoning effort is an integer 1-100. Aliases: low=50, high=75, max=100. Default high.
3. Mid-conversation system messages use `<｜System｜>`.

Thinking mode defaults on. The generation prompt ends with `<｜Assistant｜>` and an open think block. Chat mode inserts `</think>` immediately.

Tool calls are a `<｜DSML｜ calls>` block. String parameters set `string="true"`. Other types are JSON with `string="false"`. Parallel tool calls are multiple `<｜DSML｜ invoke>` entries in one block. That is the format surface for the 1214 parallel-tool-call behavior. The model card attributes the latency win to parallel tool calling. The template itself already allows multiple invoke blocks.

`generation_config.json` is absent. Use the model-card sampling table unless a serving engine overrides it.
