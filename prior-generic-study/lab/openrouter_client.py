"""Minimal OpenRouter chat client using only the Python standard library."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash-1214"


def require_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise SystemExit("OPENROUTER_API_KEY is not set")
    return key


def build_payload(
    *,
    model: str,
    messages: list[dict[str, Any]],
    provider: str | None,
    max_tokens: int,
    temperature: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "provider": {
            "allow_fallbacks": False,
        },
    }
    if provider:
        payload["provider"]["order"] = [provider]
    if extra:
        payload.update(extra)
    return payload


def stream_chat(payload: dict[str, Any], api_key: str) -> dict[str, Any]:
    """Send a streaming chat completion and return timing plus the final usage."""
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        API_URL,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/cparikh-lab/deepseek",
            "X-Title": "deepseek-study-notes-lab",
        },
    )

    started = time.perf_counter()
    first_token_at: float | None = None
    last_token_at: float | None = None
    text_parts: list[str] = []
    usage: dict[str, Any] | None = None
    provider_name: str | None = None
    error: str | None = None

    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            provider_name = response.headers.get("X-Provider") or response.headers.get(
                "x-provider"
            )
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if chunk.get("usage"):
                    usage = chunk["usage"]
                if chunk.get("provider"):
                    provider_name = chunk["provider"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning") or ""
                if piece:
                    now = time.perf_counter()
                    if first_token_at is None:
                        first_token_at = now
                    last_token_at = now
                    if delta.get("content"):
                        text_parts.append(delta["content"])
    except urllib.error.HTTPError as exc:
        error = f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')}"
    except Exception as exc:  # noqa: BLE001 - lab script records the failure
        error = str(exc)

    finished = time.perf_counter()
    ttft_ms = None if first_token_at is None else (first_token_at - started) * 1000.0
    decode_s = None
    if first_token_at is not None and last_token_at is not None:
        decode_s = max(last_token_at - first_token_at, 1e-9)

    completion_tokens = None
    cached_tokens = None
    prompt_tokens = None
    cost = None
    if usage:
        completion_tokens = usage.get("completion_tokens")
        prompt_tokens = usage.get("prompt_tokens")
        details = usage.get("prompt_tokens_details") or {}
        cached_tokens = details.get("cached_tokens")
        cost = usage.get("cost")
        if cost is None:
            cost = usage.get("total_cost")

    tok_s = None
    if completion_tokens and decode_s:
        tok_s = completion_tokens / decode_s

    return {
        "ok": error is None and first_token_at is not None,
        "error": error,
        "provider": provider_name,
        "ttft_ms": ttft_ms,
        "wall_ms": (finished - started) * 1000.0,
        "output_tok_s": tok_s,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "cost": cost,
        "text": "".join(text_parts),
        "usage": usage,
    }
