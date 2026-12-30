#!/usr/bin/env python3
"""Download public metadata for DeepSeek-V4.1-Flash-1214 and comparison configs.

Does not download safetensors weight payloads. Tokenizer and the safetensors
index are metadata and are saved under data/sources/.
"""

from __future__ import annotations

import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    DATA_DIR,
    HF_API,
    HF_BASE,
    HF_REPO,
    SOURCES_DIR,
    ensure_dirs,
    http_get,
    write_json,
)

FILES = [
    "config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
    "inference/config.json",
    "README.md",
]

COMPARE = {
    "DeepSeek-V3": "https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json",
    "DeepSeek-V3.2": "https://huggingface.co/deepseek-ai/DeepSeek-V3.2/raw/main/config.json",
    "DeepSeek-V4-Flash": "https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/main/config.json",
    "DeepSeek-V4-Pro": "https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/raw/main/config.json",
    "DeepSeek-V4.1-Flash": "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/raw/main/config.json",
    "DeepSeek-V4.1-Flash-1017": "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/raw/main/config.json",
}

ABSENT = [
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    ensure_dirs()
    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest = {
        "hf_repo": HF_REPO,
        "fetched_at_utc": fetched_at,
        "files": {},
        "absent": {},
        "compare_configs": {},
    }

    api = http_get(HF_API)
    (SOURCES_DIR / "hf_api_model.json").write_bytes(api)
    manifest["hf_api_sha256"] = sha256(api)

    tree = http_get(f"{HF_API}/tree/main?recursive=true")
    (SOURCES_DIR / "hf_tree.json").write_bytes(tree)

    for rel in FILES:
        data = http_get(f"{HF_BASE}/{rel}")
        dest = SOURCES_DIR / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        manifest["files"][rel] = {"bytes": len(data), "sha256": sha256(data)}
        print(f"saved {rel} ({len(data)} bytes)")

    for name in ABSENT:
        url = f"{HF_BASE}/{name}"
        try:
            http_get(url, retries=1)
            manifest["absent"][name] = "present_unexpectedly"
        except Exception as exc:
            manifest["absent"][name] = f"not_found: {type(exc).__name__}"
        print(f"absent check {name}: {manifest['absent'][name]}")

    compare_dir = SOURCES_DIR / "compare"
    compare_dir.mkdir(parents=True, exist_ok=True)
    for name, url in COMPARE.items():
        data = http_get(url)
        dest = compare_dir / f"{name}.config.json"
        dest.write_bytes(data)
        manifest["compare_configs"][name] = {
            "url": url,
            "bytes": len(data),
            "sha256": sha256(data),
        }
        print(f"saved compare {name}")

    write_json(DATA_DIR / "sources_manifest.json", manifest)
    print("wrote data/sources_manifest.json")


if __name__ == "__main__":
    main()
