#!/usr/bin/env python3
"""Measure tokenizer.json and tokenizer_config.json for this checkpoint."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA_DIR, SOURCES_DIR, ensure_dirs, read_json, write_json  # noqa: E402

INTERESTING = [
    "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<｜▁pad▁｜>",
    "<｜User｜>",
    "<｜Assistant｜>",
    "<｜System｜>",
    "<think>",
    "</think>",
    "<｜deepseek_image｜>",
    "｜DSML｜",
    "<｜latest_reminder｜>",
    "<｜action｜>",
    "<｜query｜>",
    "<｜authority｜>",
    "<｜domain｜>",
    "<｜title｜>",
    "<｜read_url｜>",
]


def main() -> None:
    ensure_dirs()
    tok = read_json(SOURCES_DIR / "tokenizer.json")
    tcfg = read_json(SOURCES_DIR / "tokenizer_config.json")
    cfg = read_json(SOURCES_DIR / "config.json")
    vocab = tok["model"]["vocab"]
    added = tok["added_tokens"]
    id_to = {i: s for s, i in vocab.items()}
    for t in added:
        id_to[t["id"]] = t["content"]
    ids = set(id_to)
    max_id = max(ids)
    missing = [i for i in range(max_id + 1) if i not in ids]

    interesting_rows = []
    added_by_content = {t["content"]: t for t in added}
    for content in INTERESTING:
        rec = {
            "content": content,
            "in_bpe_vocab": content in vocab,
            "bpe_id": vocab.get(content),
            "added": content in added_by_content,
            "added_id": added_by_content[content]["id"] if content in added_by_content else None,
            "special": added_by_content[content]["special"] if content in added_by_content else None,
        }
        interesting_rows.append(rec)

    special_added = [t for t in added if t.get("special")]
    nonspecial_added = [t for t in added if not t.get("special")]

    summary = {
        "tokenizer_class": tcfg.get("tokenizer_class"),
        "model_type": tok.get("model", {}).get("type"),
        "bpe_vocab_size": len(vocab),
        "added_tokens": len(added),
        "union_ids": len(ids),
        "max_id": max_id,
        "missing_ids": missing,
        "config_vocab_size": cfg["text_config"]["vocab_size"],
        "bos_token_id": cfg["bos_token_id"],
        "eos_token_id": cfg["eos_token_id"],
        "pad_token_id": cfg["pad_token_id"],
        "image_token_id": cfg["image_token_id"],
        "dspark_noise_token_id": cfg["text_config"]["dspark_noise_token_id"],
        "dspark_noise_token": id_to.get(cfg["text_config"]["dspark_noise_token_id"]),
        "image_token": id_to.get(cfg["image_token_id"]),
        "pad_token_config": tcfg.get("pad_token"),
        "model_max_length": tcfg.get("model_max_length"),
        "n_special_added": len(special_added),
        "n_nonspecial_added": len(nonspecial_added),
        "interesting": interesting_rows,
        "generation_config_json": "absent from the Hugging Face repo (HTTP 404 at fetch)",
    }
    write_json(DATA_DIR / "tokenizer_stats.json", summary)

    with (DATA_DIR / "special_tokens.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "content", "special", "source"])
        for t in sorted(added, key=lambda x: x["id"]):
            w.writerow([t["id"], t["content"], t.get("special"), "added_tokens"])

    print("union", len(ids), "config vocab", cfg["text_config"]["vocab_size"])
    print("dspark noise", summary["dspark_noise_token_id"], summary["dspark_noise_token"])


if __name__ == "__main__":
    main()
