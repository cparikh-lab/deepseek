#!/usr/bin/env python3
"""Measure how prompt mutations change OpenRouter cached-token counts."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from openrouter_client import DEFAULT_MODEL, build_payload, require_api_key, stream_chat

STABLE_SYSTEM = (
    "You are a careful assistant. Answer with one short sentence. "
    "Do not mention that you are an AI. Keep the wording plain."
)
STABLE_DOC = "Document:\n" + ("alpha bravo charlie delta echo foxtrot.\n" * 80)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--provider", default=None)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--pause-s", type=float, default=3.0)
    parser.add_argument("--out", default="lab/results/cache_prefix_stability.jsonl")
    return parser.parse_args()


def messages_for(case: str) -> list[dict[str, str]]:
    system = STABLE_SYSTEM
    user = STABLE_DOC + "\nQuestion: name the first word of the document."
    if case == "timestamp_prefix":
        system = f"Request-Time: {time.time()}\n" + STABLE_SYSTEM
    elif case == "whitespace":
        user = user + " "
    elif case == "new_suffix":
        user = STABLE_DOC + "\nQuestion: name the last word of the document."
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def run_case(args: argparse.Namespace, api_key: str, case: str) -> dict:
    payload = build_payload(
        model=args.model,
        messages=messages_for(case),
        provider=args.provider,
        max_tokens=args.max_tokens,
        temperature=0.0,
    )
    result = stream_chat(payload, api_key)
    prompt_tokens = result["prompt_tokens"] or 0
    cached = result["cached_tokens"]
    hit_rate = None
    if cached is not None and prompt_tokens:
        hit_rate = cached / prompt_tokens
    return {
        "lab": "cache_prefix_stability",
        "case": case,
        "model": args.model,
        "requested_provider": args.provider,
        "hit_rate": hit_rate,
        **{k: v for k, v in result.items() if k != "text"},
        "text": result["text"],
    }


def main() -> int:
    args = parse_args()
    api_key = require_api_key()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Cold request, then an identical prefix with a new suffix, then mutations.
    sequence = [
        "cold",
        "new_suffix",
        "timestamp_prefix",
        "whitespace",
    ]
    with out_path.open("a", encoding="utf-8") as handle:
        for case in sequence:
            row = run_case(args, api_key, case)
            handle.write(json.dumps(row) + "\n")
            print(
                json.dumps(
                    {
                        "case": case,
                        "cached_tokens": row["cached_tokens"],
                        "prompt_tokens": row["prompt_tokens"],
                        "hit_rate": row["hit_rate"],
                        "error": row["error"],
                    }
                )
            )
            time.sleep(args.pause_s)
    print(f"wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
