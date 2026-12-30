"""Shared helpers for the DeepSeek-V4.1-Flash-1214 teardown.

All measurements in this repository are derived from public metadata and
safetensors headers. Full weight files are never downloaded.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
SOURCES_DIR = DATA_DIR / "sources"

HF_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
HF_REVISION = "main"
HF_BASE = f"https://huggingface.co/{HF_REPO}/resolve/{HF_REVISION}"
HF_API = f"https://huggingface.co/api/models/{HF_REPO}"

USER_AGENT = "deepseek-v41-flash-1214-teardown/1.0 (research; range-reads only)"

# SI units used in prose. 1 MB = 10^6 bytes, 1 GB = 10^9 bytes.
# Binary units are labeled MiB/GiB when an engine document uses them.
MB = 1_000_000
GB = 1_000_000_000
MIB = 1 << 20
GIB = 1 << 30


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SOURCES_DIR.mkdir(parents=True, exist_ok=True)


def http_get(url: str, timeout: int = 120, retries: int = 5) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last_err = exc
            time.sleep(2**attempt)
    raise RuntimeError(f"GET failed after {retries} tries: {url}") from last_err


def http_range(url: str, start: int, end: int, timeout: int = 120, retries: int = 5) -> bytes:
    """Inclusive byte range. Follows redirects. Requires HTTP 206 or a full 200."""
    last_err: Exception | None = None
    headers = {
        "User-Agent": USER_AGENT,
        "Range": f"bytes={start}-{end}",
    }
    for attempt in range(retries):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
                expected = end - start + 1
                if len(data) != expected:
                    raise RuntimeError(
                        f"range {start}-{end} returned {len(data)} bytes, expected {expected} from {url}"
                    )
                return data
        except (urllib.error.URLError, TimeoutError, ConnectionError, RuntimeError) as exc:
            last_err = exc
            time.sleep(2**attempt)
    raise RuntimeError(f"RANGE failed after {retries} tries: {url} {start}-{end}") from last_err


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_si(n_bytes: int) -> str:
    if n_bytes >= GB:
        return f"{n_bytes / GB:.3f} GB"
    if n_bytes >= MB:
        return f"{n_bytes / MB:.3f} MB"
    if n_bytes >= 1000:
        return f"{n_bytes / 1000:.3f} kB"
    return f"{n_bytes} B"


def fmt_params(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.3f}B"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.3f}M"
    return str(n)
