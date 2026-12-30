#!/usr/bin/env python3
"""Compare reasoning-effort settings on a checkable prompt."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from openrouter_client import DEFAULT_MODEL, build_payload, require_api_key, stream_chat

PROMPT = {
    "id": "modexp",
    "success": lambda text: "7" in text,
    "messages": [
        {
            "role": "user",
            "content": "What is 3^5 mod 10? Reply with the integer only.",
        }
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--provider", default=None)
    parser.add_argument("--efforts", default="1,50,100")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--out", default="lab/results/effort_cost.jsonl")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    api_key = require_api_key()
    efforts = [int(item.strip()) for item in args.efforts.split(",") if item.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("a", encoding="utf-8") as handle:
        for effort in efforts:
            payload = build_payload(
                model=args.model,
                messages=PROMPT["messages"],
                provider=args.provider,
                max_tokens=args.max_tokens,
                temperature=0.0,
                extra={"reasoning": {"effort": effort}},
            )
            result = stream_chat(payload, api_key)
            success = bool(result["ok"] and PROMPT["success"](result["text"]))
            row = {
                "lab": "effort_cost",
                "effort": effort,
                "prompt_id": PROMPT["id"],
                "success": success,
                **{k: v for k, v in result.items() if k != "text"},
                "text": result["text"],
            }
            handle.write(json.dumps(row) + "\n")
            print(
                json.dumps(
                    {
                        "effort": effort,
                        "completion_tokens": result["completion_tokens"],
                        "wall_ms": result["wall_ms"],
                        "success": success,
                        "error": result["error"],
                    }
                )
            )
    print(f"wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
