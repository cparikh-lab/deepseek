# Self-hosting

Sources: [`data/hosting_math.json`](../../data/hosting_math.json), [`data/kv_cache.json`](../../data/kv_cache.json), NVIDIA H200 page, NVIDIA HGX reference architecture, vLLM recipe, SGLang cookbook, DeepSeek changelog.

## Memory math

| Item | Size |
| --- | --- |
| Checkpoint payload | 510.286 GB |
| Engram tables | 196.614 GB |
| Weights minus Engram tables | 313.672 GB |
| Global KV at 1M tokens | 0.933 GB per sequence |
| Window KV, all layers | 2.906 MB |

Hardware capacities from NVIDIA:

| Node | Memory |
| --- | --- |
| 1x H200 | 141 GB |
| 1x B200 | 180 GB |
| 8x H200 | 1,128 GB |
| 8x B200 | 1,440 GB |

One H200 or one B200 cannot hold 510.286 GB. An 8-GPU H200 node has 617.714 GB left after the checkpoint. An 8-GPU B200 node has 929.714 GB left. Those leftovers are upper bounds. Activations, fragmentation, and engine workspace are excluded.

vLLM's recipe states `vram_minimum_gb: 614`, which it describes as the checkpoint footprint times a 1.2 headroom factor. It says that fits one GB200 NVL4 tray at TP4, or one 8-GPU H200 node with room for KV. The recipe also documents Engram CPU offload on H200 TP4.

The DeepSeek changelog says V4.1 Flash was jointly trained on NVIDIA and Ascend 950DT. SGLang publishes Ascend A3 and 950PR/DT launch commands for 1214. vLLM's recipe lists Ascend 910B, 910C, and 950DT presets.

## Engines

Documented support:

- vLLM recipe for DeepSeek-V4.1-Flash, with 1214 as variant `fp8_1214`. Install note on the recipe page: vLLM 0.31.0+. The recipe says verified numbers were taken on the September checkpoint.
- SGLang cookbook for DeepSeek-V4.1, with a 1214 variant. The cookbook says support had not shipped in a stock SGLang release and points at preview Docker images.
- DeepSeek `inference/` reference code, TP example `MP=8`.

No other engine is treated as supported here unless a primary engine doc names 1214 or V4.1 Flash.

## Cost per 1M tokens, estimate only

[`data/hosting_math.json`](../../data/hosting_math.json) stores parameterized estimates. Hourly node prices and throughputs are assumptions, not invoices and not published list prices.

Formula: `usd_per_hour / (tok_s * 3600 / 1e6)`.

| Assumed node price | Assumed aggregate decode | Estimated $ / 1M output tokens |
| --- | --- | --- |
| $20 / hour for 8x H200 | 1,000 tok/s | $5.556 |
| $20 / hour for 8x H200 | 4,000 tok/s | $1.389 |
| $30 / hour for 8x B200 | 1,000 tok/s | $8.333 |
| $30 / hour for 8x B200 | 4,000 tok/s | $2.083 |

These estimates ignore prefill, idle time, failed requests, and cache storage. DeepSeek off-peak output list price is $0.60 / 1M. A self-host estimate above that number means the assumed utilization is too low to beat the API on output tokens alone. Replace the assumed rate and throughput with measured values before using the formula for a purchase decision.
