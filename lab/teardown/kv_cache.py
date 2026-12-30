#!/usr/bin/env python3
"""Compute KV cache bytes per token from config.json and inference/model.py.

Global KV (paper: 890 bytes/token) is the compressed main KV plus indexer K
owned by kv_source_layer_ids. Sliding-window KV is per layer and bounded by
window_size, so it does not grow with sequence length after the window fills.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA_DIR, SOURCES_DIR, ensure_dirs, read_json, write_json  # noqa: E402


def main() -> None:
    ensure_dirs()
    cfg = read_json(SOURCES_DIR / "config.json")["text_config"]
    head_dim = cfg["head_dim"]
    window = cfg["sliding_window"]
    n_layers = cfg["num_hidden_layers"]
    n_mtp = cfg["num_nextn_predict_layers"]
    ratios = cfg["compress_ratios"]
    kv_sources = cfg["kv_source_layer_ids"]
    index_sources = cfg["index_source_layer_ids"]
    index_head_dim = cfg["index_head_dim"]
    index_n_heads = cfg["index_n_heads"]
    index_topk = cfg["index_topk"]

    # Compressed main KV: MXFP4 E2M1, one E4M3 scale per 16 channels.
    # model.py: fp4_act_quant(latent, 16, True, scale_dtype=torch.float8_e4m3fn)
    main_payload = head_dim // 2
    main_scales = head_dim // 16
    main_bytes_per_entry = main_payload + main_scales

    # Indexer K: FP4, block 32, E8M0 scales.
    # model.py: fp4_act_quant(k, fp4_block_size, True) with fp4_block_size = 32
    index_payload = index_head_dim // 2
    index_scales = index_head_dim // 32
    index_bytes_per_entry = index_payload + index_scales

    # Window KV: FP8 over the whole post-RoPE vector, block 32, UE8M0/E8M0 scales.
    # model.py: act_quant(kv, fp8_block_size, scale_fmt, scale_dtype, True)
    window_payload = head_dim  # 1 byte per FP8 value
    window_scales = head_dim // 32
    window_bytes_per_slot = window_payload + window_scales

    sources = []
    global_bytes_per_token = 0.0
    for lid in kv_sources:
        ratio = ratios[lid]
        main_amortized = main_bytes_per_entry / ratio
        index_amortized = index_bytes_per_entry / ratio
        sources.append(
            {
                "layer_id": lid,
                "compress_ratio": ratio,
                "main_kv_bytes_per_entry": main_bytes_per_entry,
                "indexer_k_bytes_per_entry": index_bytes_per_entry,
                "main_kv_bytes_per_token": main_amortized,
                "indexer_k_bytes_per_token": index_amortized,
                "global_bytes_per_token": main_amortized + index_amortized,
            }
        )
        global_bytes_per_token += main_amortized + index_amortized

    # Layer roles from config + paper CSA2 modes, cross-checked against model.py:
    # kv_source => Full (owns compressed KV and indexer K)
    # index_source and not kv_source => Reindex
    # compress_ratio > 0 and not index_source => Reuse
    # compress_ratio == 0 => SWA only
    layer_roles = []
    for lid in range(n_layers + n_mtp):
        ratio = ratios[lid]
        if lid >= n_layers:
            role = "dspark_swa"
        elif ratio == 0:
            role = "swa_only"
        elif lid in kv_sources:
            role = "csa2_full"
        elif lid in index_sources:
            role = "csa2_reindex"
        else:
            role = "csa2_reuse"
        layer_roles.append(
            {
                "layer_id": lid,
                "compress_ratio": ratio,
                "role": role,
                "owns_compressed_kv": lid in kv_sources,
                "owns_indexer": lid in index_sources,
                "stack": "encoder" if lid < 20 else ("decoder" if lid < 40 else "dspark"),
            }
        )

    # Persistent / runtime footprints at selected lengths.
    # Runtime global grows with sequence length.
    # Window KV: n_layers * window * bytes_per_slot, plus DSpark windows.
    window_runtime_bytes = (n_layers + n_mtp) * window * window_bytes_per_slot

    lengths = [128, 4096, 65536, 1048576]
    footprints = []
    for n in lengths:
        global_bytes = global_bytes_per_token * n
        footprints.append(
            {
                "seq_len": n,
                "global_kv_bytes": global_bytes,
                "global_kv_gb": global_bytes / 1e9,
                "window_kv_bytes_all_layers": window_runtime_bytes,
                "window_kv_mb": window_runtime_bytes / 1e6,
            }
        )

    # Naive contrast: if every CSA2 layer kept its own compressed cache.
    naive = 0.0
    for lid in range(n_layers):
        ratio = ratios[lid]
        if ratio:
            naive += (main_bytes_per_entry + index_bytes_per_entry) / ratio

    out = {
        "source": {
            "config": "data/sources/config.json",
            "kernels": "inference/model.py Attention._compress_kv, Attention._window_kv, Indexer.forward",
        },
        "constants": {
            "head_dim": head_dim,
            "window_size": window,
            "index_head_dim": index_head_dim,
            "index_n_heads": index_n_heads,
            "index_topk": index_topk,
            "main_kv_format": "MXFP4 E2M1 payload + E4M3 scale per 16 channels",
            "indexer_k_format": "MXFP4 E2M1 payload + E8M0 scale per 32 channels",
            "window_kv_format": "FP8 E4M3 payload + E8M0 scale per 32 channels",
            "main_bytes_per_compressed_entry": main_bytes_per_entry,
            "indexer_bytes_per_compressed_entry": index_bytes_per_entry,
            "window_bytes_per_slot": window_bytes_per_slot,
        },
        "kv_sources": sources,
        "global_kv_bytes_per_token": global_bytes_per_token,
        "paper_claimed_global_kv_bytes_per_token": 890,
        "matches_paper_890": abs(global_bytes_per_token - 890) < 1e-9,
        "naive_unshared_global_bytes_per_token": naive,
        "sharing_reduction_factor": naive / global_bytes_per_token if global_bytes_per_token else None,
        "window_runtime_bytes_all_layers": window_runtime_bytes,
        "layer_roles": layer_roles,
        "footprints": footprints,
        "math": {
            "main_entry": f"{head_dim}/2 + {head_dim}/16 = {main_payload} + {main_scales} = {main_bytes_per_entry}",
            "index_entry": f"{index_head_dim}/2 + {index_head_dim}/32 = {index_payload} + {index_scales} = {index_bytes_per_entry}",
            "window_slot": f"{head_dim} + {head_dim}/32 = {window_payload} + {window_scales} = {window_bytes_per_slot}",
            "per_token": " + ".join(
                f"({main_bytes_per_entry}+{index_bytes_per_entry})/{s['compress_ratio']}" for s in sources
            )
            + f" = {global_bytes_per_token}",
        },
    }
    write_json(DATA_DIR / "kv_cache.json", out)

    with (DATA_DIR / "layer_roles.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(layer_roles[0].keys()))
        w.writeheader()
        w.writerows(layer_roles)

    print("global KV bytes/token", global_bytes_per_token)
    print("matches 890", out["matches_paper_890"])
    print("naive unshared", naive)
    print("window runtime MB", window_runtime_bytes / 1e6)


if __name__ == "__main__":
    main()
