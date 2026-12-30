#!/usr/bin/env python3
"""Flatten config.json fields and diff against V3, V3.2, V4, and earlier V4.1 Flash."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA_DIR, SOURCES_DIR, ensure_dirs, write_json  # noqa: E402


def flatten(obj, prefix=""):
    rows = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else k
            rows.extend(flatten(v, key))
    elif isinstance(obj, list):
        rows.append((prefix, json.dumps(obj, separators=(",", ":"))))
    else:
        rows.append((prefix, json.dumps(obj) if not isinstance(obj, str) else obj))
    return rows


def load(path: Path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def main() -> None:
    ensure_dirs()
    cfg, sha = load(SOURCES_DIR / "config.json")
    fields = flatten(cfg)
    with (DATA_DIR / "config_fields.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["field", "value"])
        for k, v in fields:
            w.writerow([k, v])

    compare_dir = SOURCES_DIR / "compare"
    targets = {
        "v3": compare_dir / "DeepSeek-V3.config.json",
        "v32": compare_dir / "DeepSeek-V3.2.config.json",
        "v4_flash": compare_dir / "DeepSeek-V4-Flash.config.json",
        "v4_pro": compare_dir / "DeepSeek-V4-Pro.config.json",
        "v41": compare_dir / "DeepSeek-V4.1-Flash.config.json",
        "v41_1017": compare_dir / "DeepSeek-V4.1-Flash-1017.config.json",
    }
    this = dict(fields)
    diffs = {}
    hashes = {"1214": sha}
    for name, path in targets.items():
        other, other_sha = load(path)
        hashes[name] = other_sha
        other_flat = dict(flatten(other))
        keys = sorted(set(this) | set(other_flat))
        rows = []
        for k in keys:
            a = this.get(k)
            b = other_flat.get(k)
            if a != b:
                rows.append({"field": k, "v1214": a, "other": b})
        diffs[name] = {
            "identical_bytes": other_sha == sha,
            "n_field_diffs": len(rows),
            "diffs": rows,
        }

    write_json(
        DATA_DIR / "config_diff.json",
        {"sha256": hashes, "diffs": {k: {"identical_bytes": v["identical_bytes"], "n_field_diffs": v["n_field_diffs"]} for k, v in diffs.items()}, "detail": diffs},
    )
    print("1214 sha", sha)
    for name, rec in diffs.items():
        print(name, "identical" if rec["identical_bytes"] else f"{rec['n_field_diffs']} field diffs")


if __name__ == "__main__":
    main()
