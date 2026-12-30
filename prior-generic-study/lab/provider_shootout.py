#!/usr/bin/env python3
"""Provider shootout against OpenRouter with fallbacks disabled."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from openrouter_client import DEFAULT_MODEL, build_payload, require_api_key, stream_chat

PROMPTS = [
    {
        "id": "arith",
        "success": lambda text: "408" in text.replace(",", ""),
        "messages": [
            {
                "role": "user",
                "content": "Compute 17 * 24. Reply with the integer only.",
            }
        ],
    },
    {
        "id": "json",
        "success": lambda text: '"ok"' in text and "true" in text.lower(),
        "messages": [
            {
                "role": "user",
                "content": 'Return a JSON object with keys "ok" and "n" where ok is true and n is 3. No markdown.',
            }
        ],
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--provider", default=None, help="OpenRouter provider slug")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--out",
        default="lab/results/provider_shootout.jsonl",
        help="JSONL path for raw measurements",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    api_key = require_api_key()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("a", encoding="utf-8") as handle:
        for prompt in PROMPTS:
            for run in range(1, args.runs + 1):
                payload = build_payload(
                    model=args.model,
                    messages=prompt["messages"],
                    provider=args.provider,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                )
                result = stream_chat(payload, api_key)
                success = bool(result["ok"] and prompt["success"](result["text"]))
                row = {
                    "lab": "provider_shootout",
                    "model": args.model,
                    "requested_provider": args.provider,
                    "prompt_id": prompt["id"],
                    "run": run,
                    "success": success,
                    **{k: v for k, v in result.items() if k != "text"},
                    "text": result["text"],
                }
                handle.write(json.dumps(row) + "\n")
                print(
                    json.dumps(
                        {
                            "prompt_id": prompt["id"],
                            "run": run,
                            "provider": result["provider"],
                            "ttft_ms": result["ttft_ms"],
                            "output_tok_s": result["output_tok_s"],
                            "cached_tokens": result["cached_tokens"],
                            "cost": result["cost"],
                            "success": success,
                            "error": result["error"],
                        }
                    )
                )
    print(f"wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
