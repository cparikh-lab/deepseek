#!/usr/bin/env python3
"""Run the full teardown measurement pipeline."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = [
    "fetch_sources.py",
    "read_headers.py",
    "analyze_tensors.py",
    "kv_cache.py",
    "tokenizer_stats.py",
    "config_diff.py",
    "scrape_openrouter.py",
    "hosting_math.py",
]


def main() -> None:
    for step in STEPS:
        print(f"\n===== {step} =====", flush=True)
        subprocess.check_call([sys.executable, str(HERE / step)])


if __name__ == "__main__":
    main()
