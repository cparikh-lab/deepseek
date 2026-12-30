#!/usr/bin/env python3
"""Self-host memory math from measured weight bytes and KV-per-token math.

Cost figures are estimates. Assumptions are written into the output JSON.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA_DIR, ensure_dirs, read_json, write_json  # noqa: E402

# Hardware capacities from NVIDIA public pages / reference architecture docs.
HARDWARE = {
    "H200_SXM": {"memory_gb": 141, "source": "https://www.nvidia.com/en-us/data-center/h200/"},
    "B200_SXM": {"memory_gb": 180, "source": "https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components"},
    "HGX_H200_8": {"memory_gb": 1128, "source": "https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components"},
    "HGX_B200_8": {"memory_gb": 1440, "source": "https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components"},
}


def main() -> None:
    ensure_dirs()
    params = read_json(DATA_DIR / "param_summary.json")
    kv = read_json(DATA_DIR / "kv_cache.json")
    weight_bytes = params["total_nbytes"]
    engram_bytes = params["engram"]["table_nbytes"]
    global_bpt = kv["global_kv_bytes_per_token"]
    window_bytes = kv["window_runtime_bytes_all_layers"]

    nodes = []
    for name, hw in HARDWARE.items():
        cap = hw["memory_gb"] * 1e9
        nodes.append(
            {
                "name": name,
                "capacity_gb": hw["memory_gb"],
                "source": hw["source"],
                "weights_fit": cap >= weight_bytes,
                "headroom_after_weights_gb": (cap - weight_bytes) / 1e9,
                "headroom_after_weights_and_engram_offload_gb": (cap - (weight_bytes - engram_bytes)) / 1e9,
            }
        )

    # Concurrent 1M-token sequences that fit in leftover HBM after weights.
    # This ignores activations, fragmentation, and engine workspace.
    seq = 1_048_576
    per_seq_global = global_bpt * seq
    leftover_8xh200 = HARDWARE["HGX_H200_8"]["memory_gb"] * 1e9 - weight_bytes
    leftover_8xb200 = HARDWARE["HGX_B200_8"]["memory_gb"] * 1e9 - weight_bytes

    # Cost estimate. Hourly rates are ASSUMPTIONS, not measured invoices.
    # We do not invent a market price: the estimate is parameterized.
    assumed_rates = [
        {"label": "assumed_8xH200_usd_per_hour", "usd_per_hour": 20.0},
        {"label": "assumed_8xB200_usd_per_hour", "usd_per_hour": 30.0},
    ]
    assumed_throughputs = [
        {"label": "assumed_decode_tok_s_aggregate", "tok_s": 1000},
        {"label": "assumed_decode_tok_s_aggregate", "tok_s": 4000},
    ]
    estimates = []
    for rate in assumed_rates:
        for thr in assumed_throughputs:
            tokens_per_hour = thr["tok_s"] * 3600
            usd_per_m = rate["usd_per_hour"] / (tokens_per_hour / 1_000_000)
            estimates.append(
                {
                    "rate_label": rate["label"],
                    "usd_per_hour_assumed": rate["usd_per_hour"],
                    "throughput_label": thr["label"],
                    "tok_s_assumed": thr["tok_s"],
                    "usd_per_1m_output_tokens_estimate": usd_per_m,
                    "formula": "usd_per_hour / (tok_s * 3600 / 1e6)",
                }
            )

    out = {
        "weight_bytes": weight_bytes,
        "weight_gb": weight_bytes / 1e9,
        "engram_table_bytes": engram_bytes,
        "engram_table_gb": engram_bytes / 1e9,
        "weights_minus_engram_gb": (weight_bytes - engram_bytes) / 1e9,
        "global_kv_bytes_per_token": global_bpt,
        "global_kv_gb_at_1m": per_seq_global / 1e9,
        "window_kv_bytes_all_layers": window_bytes,
        "window_kv_mb": window_bytes / 1e6,
        "nodes": nodes,
        "one_m_sequences_in_leftover_hbm_ignoring_workspace": {
            "8xH200": leftover_8xh200 / per_seq_global if per_seq_global else None,
            "8xB200": leftover_8xb200 / per_seq_global if per_seq_global else None,
            "note": "Upper bound from leftover HBM after checkpoint bytes. Activations, fragmentation, and engine workspace are excluded, so real concurrency is lower.",
        },
        "cost_estimates": {
            "disclaimer": "ESTIMATE ONLY. Hourly node prices and throughputs below are labeled assumptions, not measured invoices or published list prices.",
            "estimates": estimates,
        },
        "vllm_recipe_vram_minimum_gb": 614,
        "vllm_recipe_source": "https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash",
    }
    write_json(DATA_DIR / "hosting_math.json", out)
    print("weights GB", out["weight_gb"])
    print("1M global KV GB", out["global_kv_gb_at_1m"])
    for n in nodes:
        print(n["name"], "fit", n["weights_fit"], "headroom GB", round(n["headroom_after_weights_gb"], 3))


if __name__ == "__main__":
    main()
