#!/usr/bin/env python3
"""Scrape OpenRouter public endpoints for V4.1 Flash 1214 and sibling slugs.

Sources:
- GET https://openrouter.ai/api/v1/models
- GET https://openrouter.ai/api/v1/models/{author}/{slug}/endpoints
- Public model HTML page, used only for p50 latency/throughput because the
  endpoints API returned null latency_last_30m / throughput_last_30m at fetch time.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA_DIR, SOURCES_DIR, ensure_dirs, http_get, write_json  # noqa: E402

MODELS = [
    "deepseek/deepseek-v4.1-flash-1214",
    "deepseek/deepseek-v4.1-flash-1017",
    "deepseek/deepseek-v4.1-flash",
]

PAGE = {
    "deepseek/deepseek-v4.1-flash-1214": "https://openrouter.ai/deepseek/deepseek-v4.1-flash-1214",
    "deepseek/deepseek-v4.1-flash-1017": "https://openrouter.ai/deepseek/deepseek-v4.1-flash-1017",
    "deepseek/deepseek-v4.1-flash": "https://openrouter.ai/deepseek/deepseek-v4.1-flash",
}


def per_million(x) -> float | None:
    if x is None or x == "":
        return None
    return float(x) * 1_000_000


def extract_page_stats(html: str) -> list[dict]:
    """Pull endpoint stats objects out of the public model page flight payload."""
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.S)
    blob = None
    for s in scripts:
        if "p50_latency" in s and "provider_name" in s:
            blob = s
            break
    if blob is None:
        return []
    m = re.search(r'self\.__next_f\.push\(\[1,"(.*)"\]\)\s*$', blob, flags=re.S)
    if not m:
        return []
    raw = m.group(1)
    # The flight payload is a JSON-encoded string.
    try:
        decoded = json.loads(f'"{raw}"')
    except json.JSONDecodeError:
        decoded = raw.encode("utf-8").decode("unicode_escape")

    # Find endpoint objects by scanning for provider_name occurrences near stats.
    stats = []
    for match in re.finditer(r'"provider_name":"(.*?)"', decoded):
        provider = match.group(1)
        # Endpoint objects place provider_info.slug and stats near provider_name.
        chunk = decoded[match.start() : match.start() + 8000]
        slug_m = re.search(r'"provider_slug":"(.*?)"', chunk)
        display_m = re.search(r'"provider_display_name":"(.*?)"', chunk)
        quant_m = re.search(r'"quantization":"(.*?)"', chunk)
        lat_m = re.search(r'"p50_latency":([0-9.]+|null)', chunk)
        thr_m = re.search(r'"p50_throughput":([0-9.]+|null)', chunk)
        stats.append(
            {
                "provider_name": provider,
                "provider_display_name": display_m.group(1) if display_m else None,
                "tag": slug_m.group(1) if slug_m else None,
                "quantization": quant_m.group(1) if quant_m else None,
                "p50_latency_ms": None if not lat_m or lat_m.group(1) == "null" else float(lat_m.group(1)),
                "p50_throughput_tok_s": None if not thr_m or thr_m.group(1) == "null" else float(thr_m.group(1)),
            }
        )
    return stats


def main() -> None:
    ensure_dirs()
    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    or_dir = SOURCES_DIR / "openrouter"
    or_dir.mkdir(parents=True, exist_ok=True)

    models_raw = http_get("https://openrouter.ai/api/v1/models")
    (or_dir / "models.json").write_bytes(models_raw)
    models = json.loads(models_raw)["data"]
    catalog = {m["id"]: m for m in models}

    all_rows = []
    page_stats_all = {}
    endpoint_meta = {}

    for model_id in MODELS:
        slug = model_id.split("/", 1)[1]
        url = f"https://openrouter.ai/api/v1/models/{model_id}/endpoints"
        raw = http_get(url)
        (or_dir / f"{slug}.endpoints.json").write_bytes(raw)
        payload = json.loads(raw)["data"]
        endpoints = payload["endpoints"]
        endpoint_meta[model_id] = {
            "n_endpoints": len(endpoints),
            "n_providers": len({e["provider_name"] for e in endpoints}),
            "catalog_pricing": catalog.get(model_id, {}).get("pricing"),
            "catalog_context_length": catalog.get(model_id, {}).get("context_length"),
        }

        html = http_get(PAGE[model_id]).decode("utf-8", errors="replace")
        page_stats = extract_page_stats(html)
        page_stats_all[model_id] = page_stats
        by_tag = {s["tag"]: s for s in page_stats if s.get("tag")}
        by_provider = {}
        for s in page_stats:
            by_provider.setdefault(s["provider_name"], []).append(s)

        api_latency_non_null = sum(1 for e in endpoints if e.get("latency_last_30m") is not None)
        api_throughput_non_null = sum(1 for e in endpoints if e.get("throughput_last_30m") is not None)

        for e in endpoints:
            pricing = e.get("pricing") or {}
            tag = e.get("tag")
            page = by_tag.get(tag)
            row = {
                "fetched_at_utc": fetched_at,
                "model_id": model_id,
                "provider_name": e.get("provider_name"),
                "tag": tag,
                "endpoint_name": e.get("name"),
                "quantization": e.get("quantization"),
                "context_length": e.get("context_length"),
                "max_completion_tokens": e.get("max_completion_tokens"),
                "max_prompt_tokens": e.get("max_prompt_tokens"),
                "prompt_usd_per_m": per_million(pricing.get("prompt")),
                "completion_usd_per_m": per_million(pricing.get("completion")),
                "cache_read_usd_per_m": per_million(pricing.get("input_cache_read")),
                "discount": pricing.get("discount"),
                "supports_implicit_caching": e.get("supports_implicit_caching"),
                "service_tier": e.get("service_tier"),
                "status": e.get("status"),
                "uptime_last_30m": e.get("uptime_last_30m"),
                "uptime_last_1d": e.get("uptime_last_1d"),
                "api_latency_last_30m": e.get("latency_last_30m"),
                "api_throughput_last_30m": e.get("throughput_last_30m"),
                "page_p50_latency_ms": None if page is None else page.get("p50_latency_ms"),
                "page_p50_throughput_tok_s": None if page is None else page.get("p50_throughput_tok_s"),
                "latency_source": (
                    "endpoints_api"
                    if e.get("latency_last_30m") is not None
                    else ("model_page_p50" if page and page.get("p50_latency_ms") is not None else "unavailable")
                ),
            }
            all_rows.append(row)

        endpoint_meta[model_id]["api_latency_non_null"] = api_latency_non_null
        endpoint_meta[model_id]["api_throughput_non_null"] = api_throughput_non_null
        endpoint_meta[model_id]["page_stats_extracted"] = len(page_stats)
        print(
            f"{model_id}: {len(endpoints)} endpoints, "
            f"page stats {len(page_stats)}, api latency non-null {api_latency_non_null}"
        )

    csv_path = DATA_DIR / "providers.csv"
    fieldnames = list(all_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)

    # Spread stats for 1214
    rows_1214 = [r for r in all_rows if r["model_id"] == MODELS[0]]
    prompts = [r["prompt_usd_per_m"] for r in rows_1214 if r["prompt_usd_per_m"] is not None]
    comps = [r["completion_usd_per_m"] for r in rows_1214 if r["completion_usd_per_m"] is not None]
    caches = [r["cache_read_usd_per_m"] for r in rows_1214 if r["cache_read_usd_per_m"] not in (None,)]
    quants = {}
    for r in rows_1214:
        quants[r["quantization"]] = quants.get(r["quantization"], 0) + 1

    def spread(vals):
        if not vals:
            return None
        lo, hi = min(vals), max(vals)
        return {"min": lo, "max": hi, "ratio_max_over_min": (hi / lo) if lo else None, "n": len(vals)}

    summary = {
        "fetched_at_utc": fetched_at,
        "sources": {
            "models": "https://openrouter.ai/api/v1/models",
            "endpoints": "https://openrouter.ai/api/v1/models/{id}/endpoints",
            "pages": PAGE,
        },
        "models": endpoint_meta,
        "flash_1214": {
            "n_endpoints": len(rows_1214),
            "n_providers": len({r["provider_name"] for r in rows_1214}),
            "quantization_counts": quants,
            "prompt_usd_per_m": spread(prompts),
            "completion_usd_per_m": spread(comps),
            "cache_read_usd_per_m": spread([c for c in caches if c is not None]),
            "context_lengths": sorted({r["context_length"] for r in rows_1214}),
            "n_with_page_latency": sum(1 for r in rows_1214 if r["page_p50_latency_ms"] is not None),
            "n_with_page_throughput": sum(1 for r in rows_1214 if r["page_p50_throughput_tok_s"] is not None),
        },
    }
    write_json(DATA_DIR / "providers_summary.json", summary)
    write_json(DATA_DIR / "providers_page_stats.json", page_stats_all)
    print("wrote", csv_path)
    print(json.dumps(summary["flash_1214"], indent=2))


if __name__ == "__main__":
    main()
