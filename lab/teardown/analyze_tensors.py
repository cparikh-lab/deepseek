#!/usr/bin/env python3
"""Derive parameter counts, component breakdown, dtypes, and storage from tensors.csv.

Counting rules (stated in the notes):
- stored_numel is the product of the safetensors shape.
- Routed-expert .weight tensors are stored as I8 with two E2M1 values packed per
  byte (inference/convert.py, inference/model.py). logical_params = 2 * stored_numel
  for those tensors.
- Scale tensors are quantization metadata, not counted as model parameters.
- All other tensors contribute logical_params = stored_numel.
- Hugging Face safetensors.total counts stored elements, treating packed I8 as one
  element per byte. That figure is recorded separately.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA_DIR, SOURCES_DIR, ensure_dirs, read_json, write_json  # noqa: E402

EXPERT_WEIGHT_RE = re.compile(
    r"^(?:mtp\.\d+\.)?(?:layers\.\d+\.)?ffn\.experts\.\d+\.w[123]\.weight$"
)
# HF names after convert.py mapping still use ffn in this checkpoint.
# Confirm against actual names at runtime.


def parse_shape(s: str):
    return json.loads(s)


def classify(name: str) -> str:
    if name.endswith(".scale") or name.endswith(".scale_inv"):
        return "quant_scales"
    if name in {"embed.weight"}:
        return "embeddings"
    if name in {"head.weight"}:
        return "lm_head"
    if name.startswith("vision.") or name.startswith("aligner.") or name.startswith("image_"):
        return "vision"
    if ".engram." in name or name.endswith(".engram.embed.weight") or ".engram" in name:
        return "engram"
    if ".hc_" in name or name.startswith("hc_") or ".hc." in name:
        # hc_attn_fn etc.
        if "hc_" in name:
            return "mhc"
    if re.search(r"(^|\.)hc_", name):
        return "mhc"
    if name.startswith("mtp."):
        if ".ffn.experts." in name and "shared_experts" not in name:
            return "mtp_routed_experts"
        if ".ffn.shared_experts." in name:
            return "mtp_shared_experts"
        if ".attn." in name:
            return "mtp_attention"
        if "markov" in name or "confidence" in name or name.endswith("main_proj.weight") or "main_norm" in name:
            return "mtp_heads"
        if name.endswith(".norm.weight") or ".attn_norm." in name or ".ffn_norm." in name:
            return "mtp_norms"
        if ".ffn.gate." in name:
            return "mtp_router"
        return "mtp_other"
    if ".ffn.experts." in name and "shared_experts" not in name:
        return "routed_experts"
    if ".ffn.shared_experts." in name:
        return "shared_experts"
    if ".ffn.gate." in name:
        return "router"
    if ".attn." in name:
        return "attention"
    if name.endswith("norm.weight") or ".attn_norm." in name or ".ffn_norm." in name or name == "norm.weight":
        return "norms"
    if ".ffn." in name:
        return "dense_ffn"
    return "other"


def is_packed_fp4_weight(name: str, dtype: str) -> bool:
    if dtype != "I8":
        return False
    if "shared_experts" in name:
        return False
    return ".experts." in name and name.endswith(".weight")


def layer_id(name: str):
    m = re.match(r"layers\.(\d+)\.", name)
    if m:
        return int(m.group(1))
    m = re.match(r"mtp\.(\d+)\.", name)
    if m:
        return 40 + int(m.group(1))
    return None


def main() -> None:
    ensure_dirs()
    rows = list(csv.DictReader((DATA_DIR / "tensors.csv").open(encoding="utf-8")))
    config = read_json(SOURCES_DIR / "config.json")
    text = config["text_config"]

    # Discover name patterns
    prefixes = defaultdict(int)
    dtypes = defaultdict(lambda: {"n_tensors": 0, "stored_numel": 0, "nbytes": 0})
    components = defaultdict(
        lambda: {
            "n_tensors": 0,
            "stored_numel": 0,
            "logical_params": 0,
            "nbytes": 0,
            "by_dtype": defaultdict(lambda: {"n_tensors": 0, "stored_numel": 0, "logical_params": 0, "nbytes": 0}),
        }
    )
    unclassified = []
    packed_examples = []
    other_names = []

    total_stored = 0
    total_logical = 0
    total_nbytes = 0
    scale_nbytes = 0
    scale_numel = 0

    expert_weight_nbytes = 0
    expert_weight_stored = 0
    expert_weight_logical = 0
    expert_scale_nbytes = 0

    per_layer = defaultdict(lambda: {"logical_params": 0, "nbytes": 0, "n_tensors": 0})

    for row in rows:
        name = row["name"]
        dtype = row["dtype"]
        stored = int(row["stored_numel"])
        nbytes = int(row["nbytes"])
        packed = is_packed_fp4_weight(name, dtype)
        logical = stored * 2 if packed else stored
        is_scale = name.endswith(".scale") or name.endswith(".weight_scale_inv")
        if is_scale:
            # scales are not parameters
            logical_for_params = 0
        else:
            logical_for_params = logical

        comp = classify(name)
        if comp == "other":
            other_names.append(name)
        if packed and len(packed_examples) < 5:
            packed_examples.append({"name": name, "dtype": dtype, "shape": row["shape"], "stored_numel": stored})

        total_stored += stored
        total_nbytes += nbytes
        if is_scale:
            scale_nbytes += nbytes
            scale_numel += stored
        else:
            total_logical += logical_for_params

        dtypes[dtype]["n_tensors"] += 1
        dtypes[dtype]["stored_numel"] += stored
        dtypes[dtype]["nbytes"] += nbytes

        c = components[comp]
        c["n_tensors"] += 1
        c["stored_numel"] += stored
        c["logical_params"] += logical_for_params
        c["nbytes"] += nbytes
        bd = c["by_dtype"][dtype]
        bd["n_tensors"] += 1
        bd["stored_numel"] += stored
        bd["logical_params"] += logical_for_params
        bd["nbytes"] += nbytes

        lid = layer_id(name)
        if lid is not None:
            per_layer[lid]["logical_params"] += logical_for_params
            per_layer[lid]["nbytes"] += nbytes
            per_layer[lid]["n_tensors"] += 1

        if packed:
            expert_weight_nbytes += nbytes
            expert_weight_stored += stored
            expert_weight_logical += logical
        if ".experts." in name and "shared_experts" not in name and name.endswith(".scale"):
            expert_scale_nbytes += nbytes

        prefixes[name.split(".")[0]] += 1

    # Active parameter estimate from routing config and measured expert sizes.
    n_layers = text["num_hidden_layers"]
    n_routed = text["n_routed_experts"]
    n_act = text["num_experts_per_tok"]
    n_shared = text["n_shared_experts"]
    n_mtp = text["num_nextn_predict_layers"]
    dspark_routed = text["dspark_n_routed_experts"]
    dspark_act = text["dspark_num_experts_per_tok"]

    def expert_logical(component: str, n_experts_expected: int, n_layers_expected: int) -> dict:
        logical = components[component]["logical_params"]
        # one expert's logical params
        denom = n_experts_expected * n_layers_expected
        per_expert = logical / denom if denom else 0
        return {
            "logical_params_all_experts": logical,
            "n_experts": n_experts_expected,
            "n_layers": n_layers_expected,
            "logical_params_per_expert": per_expert,
        }

    backbone_routed = expert_logical("routed_experts", n_routed, n_layers)
    mtp_routed = expert_logical("mtp_routed_experts", dspark_routed, n_mtp)

    # Always-on decode params: everything except unselected routed experts and Engram tables
    # (Engram tables are sparsely looked up; projections stay active).
    engram_table_logical = 0
    engram_table_nbytes = 0
    engram_other_logical = 0
    for row in rows:
        name = row["name"]
        if ".engram.embed.weight" in name or name.endswith("engram.embed.weight"):
            engram_table_logical += int(row["stored_numel"])
            engram_table_nbytes += int(row["nbytes"])
        elif ".engram." in name and not name.endswith(".scale"):
            engram_other_logical += int(row["stored_numel"])

    always_on_decode = (
        total_logical
        - components["routed_experts"]["logical_params"]
        - components["mtp_routed_experts"]["logical_params"]
        - engram_table_logical
    )
    active_routed_decode = backbone_routed["logical_params_per_expert"] * n_act * n_layers
    active_mtp_routed = mtp_routed["logical_params_per_expert"] * dspark_act * n_mtp

    # Prefill CED: paper says decoder global KV comes from encoder; prefill activates 8B vs 16B decode.
    # We report a derived always-on encoder-only MoE count: layers 0-19 routed+shared+attn, plus embeddings.
    encoder_layers = set(range(0, 20))
    decoder_layers = set(range(20, 40))

    def layer_component_logical(layers, pred):
        total = 0
        for row in rows:
            name = row["name"]
            lid = layer_id(name)
            if lid not in layers:
                continue
            if name.endswith(".scale"):
                continue
            if not pred(name):
                continue
            stored = int(row["stored_numel"])
            logical = stored * 2 if is_packed_fp4_weight(name, row["dtype"]) else stored
            total += logical
        return total

    encoder_active_moe = (
        layer_component_logical(encoder_layers, lambda n: ".ffn.experts." in n and "shared" not in n)
        / n_routed
        * n_act
        + layer_component_logical(encoder_layers, lambda n: ".ffn.shared_experts." in n)
    )
    decoder_active_moe = (
        layer_component_logical(decoder_layers, lambda n: ".ffn.experts." in n and "shared" not in n)
        / n_routed
        * n_act
        + layer_component_logical(decoder_layers, lambda n: ".ffn.shared_experts." in n)
    )
    encoder_attn = layer_component_logical(encoder_layers, lambda n: ".attn." in n)
    decoder_attn = layer_component_logical(decoder_layers, lambda n: ".attn." in n)

    def logical_row(row):
        name = row["name"]
        if name.endswith(".scale"):
            return 0
        stored = int(row["stored_numel"])
        return stored * 2 if is_packed_fp4_weight(name, row["dtype"]) else stored

    embed_lm = 0
    backbone_non_routed = 0
    for row in rows:
        name = row["name"]
        lg = logical_row(row)
        if name in {"embed.weight", "head.weight", "norm.weight"}:
            embed_lm += lg
        elif name.startswith("layers."):
            if ".engram.embed.weight" in name:
                continue
            if ".ffn.experts." in name and "shared_experts" not in name:
                continue
            backbone_non_routed += lg

    decode_active = embed_lm + backbone_non_routed + active_routed_decode
    encoder_non_routed = layer_component_logical(
        encoder_layers,
        lambda n: not ((".ffn.experts." in n and "shared_experts" not in n) or ".engram.embed.weight" in n),
    )
    prefill_encoder_only = embed_lm + encoder_non_routed + encoder_active_moe
    prefill_encoder_only_excl_embed_lm = encoder_non_routed + encoder_active_moe

    # BF16 equivalent of packed expert weights
    bf16_expert_bytes = expert_weight_logical * 2
    mxfp4_expert_bytes = expert_weight_nbytes  # packed payload only
    mxfp4_expert_with_scales = expert_weight_nbytes + expert_scale_nbytes

    def freeze(comp_map):
        out = {}
        for k, v in sorted(comp_map.items()):
            out[k] = {
                "n_tensors": v["n_tensors"],
                "stored_numel": v["stored_numel"],
                "logical_params": v["logical_params"],
                "nbytes": v["nbytes"],
                "by_dtype": {dk: dict(dv) for dk, dv in sorted(v["by_dtype"].items())},
            }
        return out

    summary = {
        "counting_rules": {
            "packed_fp4": "I8 expert .weight tensors store two E2M1 values per byte; logical_params = 2 * stored_numel",
            "scales": "scale tensors excluded from logical parameter counts, included in storage bytes",
            "hf_total": "Hugging Face safetensors.parameters.I8 and safetensors.total match the unpacked logical count, not the packed byte count",
        },
        "n_tensors": len(rows),
        "total_stored_numel": total_stored,
        "total_logical_params": total_logical,
        "total_nbytes": total_nbytes,
        "scale_numel": scale_numel,
        "scale_nbytes": scale_nbytes,
        "dtypes": {k: dict(v) for k, v in sorted(dtypes.items())},
        "components": freeze(components),
        "other_tensor_names": sorted(other_names),
        "packed_fp4_examples": packed_examples,
        "expert_storage": {
            "packed_weight_nbytes": expert_weight_nbytes,
            "packed_weight_stored_numel": expert_weight_stored,
            "logical_params": expert_weight_logical,
            "scale_nbytes": expert_scale_nbytes,
            "mxfp4_payload_plus_scales_nbytes": mxfp4_expert_with_scales,
            "bf16_equivalent_weight_nbytes": bf16_expert_bytes,
            "bf16_over_mxfp4_payload_ratio": (bf16_expert_bytes / mxfp4_expert_bytes) if mxfp4_expert_bytes else None,
        },
        "engram": {
            "table_logical_params": engram_table_logical,
            "table_nbytes": engram_table_nbytes,
            "non_table_logical_params": engram_other_logical,
        },
        "active_params_derived": {
            "note": "Derived from measured expert tensor sizes and config routing. Not a runtime profiler measurement.",
            "backbone_routed": backbone_routed,
            "mtp_routed": mtp_routed,
            "always_on_excluding_routed_and_engram_tables": always_on_decode,
            "active_routed_decode_backbone": active_routed_decode,
            "active_routed_dspark_if_drafting": active_mtp_routed,
            "decode_active_backbone_plus_always_on": always_on_decode + active_routed_decode,
            "decode_active_excl_vision_mtp_engram_tables": decode_active,
            "prefill_encoder_only_including_embed_lm": prefill_encoder_only,
            "prefill_encoder_only_excl_embed_lm": prefill_encoder_only_excl_embed_lm,
            "paper_stated_decode_active": 16_000_000_000,
            "paper_stated_prefill_active": 8_000_000_000,
            "encoder_active_moe": encoder_active_moe,
            "decoder_active_moe": decoder_active_moe,
            "encoder_attention": encoder_attn,
            "decoder_attention": decoder_attn,
            "routing": {
                "n_layers": n_layers,
                "n_routed_experts": n_routed,
                "num_experts_per_tok": n_act,
                "n_shared_experts": n_shared,
                "dspark_n_routed_experts": dspark_routed,
                "dspark_num_experts_per_tok": dspark_act,
            },
        },
        "per_layer": {str(k): dict(v) for k, v in sorted(per_layer.items())},
        "top_level_prefixes": dict(prefixes),
    }
    write_json(DATA_DIR / "param_summary.json", summary)

    # CSV breakdown
    csv_path = DATA_DIR / "component_breakdown.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "component",
                "n_tensors",
                "stored_numel",
                "logical_params",
                "nbytes",
                "nbytes_mb",
                "nbytes_gb",
            ]
        )
        for name, c in sorted(summary["components"].items()):
            w.writerow(
                [
                    name,
                    c["n_tensors"],
                    c["stored_numel"],
                    c["logical_params"],
                    c["nbytes"],
                    f"{c['nbytes'] / 1e6:.6f}",
                    f"{c['nbytes'] / 1e9:.6f}",
                ]
            )
        w.writerow(
            [
                "TOTAL",
                summary["n_tensors"],
                summary["total_stored_numel"],
                summary["total_logical_params"],
                summary["total_nbytes"],
                f"{summary['total_nbytes'] / 1e6:.6f}",
                f"{summary['total_nbytes'] / 1e9:.6f}",
            ]
        )

    dtype_csv = DATA_DIR / "dtype_breakdown.csv"
    with dtype_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["dtype", "n_tensors", "stored_numel", "nbytes", "nbytes_gb"])
        for dtype, rec in summary["dtypes"].items():
            w.writerow(
                [
                    dtype,
                    rec["n_tensors"],
                    rec["stored_numel"],
                    rec["nbytes"],
                    f"{rec['nbytes'] / 1e9:.6f}",
                ]
            )

    print("logical_params", total_logical)
    print("stored_numel", total_stored)
    print("nbytes", total_nbytes)
    print("components:")
    for name, c in sorted(summary["components"].items()):
        print(f"  {name:24} logical={c['logical_params']:15d}  {c['nbytes']/1e9:.3f} GB")
    if other_names:
        print("OTHER names:")
        for n in sorted(set(other_names))[:50]:
            print(" ", n)
        print(" n_other", len(other_names))


if __name__ == "__main__":
    main()
