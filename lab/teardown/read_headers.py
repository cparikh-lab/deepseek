#!/usr/bin/env python3
"""Read every safetensors header with HTTP range requests.

Safetensors layout:
  bytes 0..7   little-endian uint64 header length N
  bytes 8..8+N-1  UTF-8 JSON header mapping tensor name -> {dtype, shape, data_offsets}

This script downloads only those header bytes, never the tensor payloads.
"""

from __future__ import annotations

import csv
import json
import struct
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    DATA_DIR,
    HF_BASE,
    SOURCES_DIR,
    ensure_dirs,
    http_range,
    read_json,
    write_json,
)

DTYPE_STORAGE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


def numel(shape) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def read_one_shard(shard: str) -> dict:
    url = f"{HF_BASE}/{shard}"
    prefix = http_range(url, 0, 7)
    header_len = struct.unpack("<Q", prefix)[0]
    if header_len <= 0 or header_len > 200_000_000:
        raise RuntimeError(f"implausible header length {header_len} for {shard}")
    header_bytes = http_range(url, 8, 8 + header_len - 1)
    header = json.loads(header_bytes)
    tensors = []
    metadata = header.pop("__metadata__", None)
    for name, info in header.items():
        dtype = info["dtype"]
        shape = info["shape"]
        start, end = info["data_offsets"]
        stored = numel(shape)
        itemsize = DTYPE_STORAGE_BYTES.get(dtype)
        nbytes = end - start
        if itemsize is not None and stored * itemsize != nbytes:
            raise RuntimeError(
                f"{shard} {name}: shape {shape} dtype {dtype} implies {stored * itemsize} bytes, offsets say {nbytes}"
            )
        tensors.append(
            {
                "name": name,
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
                "stored_numel": stored,
                "nbytes": nbytes,
            }
        )
    return {
        "shard": shard,
        "header_len": header_len,
        "n_tensors": len(tensors),
        "metadata": metadata,
        "tensors": tensors,
    }


def main() -> None:
    ensure_dirs()
    index = read_json(SOURCES_DIR / "model.safetensors.index.json")
    shards = sorted(set(index["weight_map"].values()))
    print(f"reading headers for {len(shards)} shards")

    results = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(read_one_shard, shard): shard for shard in shards}
        for fut in as_completed(futs):
            shard = futs[fut]
            rec = fut.result()
            results.append(rec)
            print(f"  {shard}: header {rec['header_len']} bytes, {rec['n_tensors']} tensors")

    results.sort(key=lambda r: r["shard"])
    headers_dir = DATA_DIR / "headers"
    headers_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    shard_summaries = []
    for rec in results:
        write_json(
            headers_dir / f"{rec['shard']}.header.json",
            {
                "shard": rec["shard"],
                "header_len": rec["header_len"],
                "n_tensors": rec["n_tensors"],
                "metadata": rec["metadata"],
                "tensors": rec["tensors"],
            },
        )
        shard_summaries.append(
            {
                "shard": rec["shard"],
                "header_len": rec["header_len"],
                "n_tensors": rec["n_tensors"],
                "payload_bytes": sum(t["nbytes"] for t in rec["tensors"]),
            }
        )
        for t in rec["tensors"]:
            all_rows.append(
                {
                    "shard": rec["shard"],
                    "name": t["name"],
                    "dtype": t["dtype"],
                    "shape": json.dumps(t["shape"]),
                    "stored_numel": t["stored_numel"],
                    "nbytes": t["nbytes"],
                    "offset_start": t["data_offsets"][0],
                    "offset_end": t["data_offsets"][1],
                }
            )

    all_rows.sort(key=lambda r: r["name"])
    csv_path = DATA_DIR / "tensors.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "shard",
                "name",
                "dtype",
                "shape",
                "stored_numel",
                "nbytes",
                "offset_start",
                "offset_end",
            ],
        )
        writer.writeheader()
        writer.writerows(all_rows)

    index_names = set(index["weight_map"])
    header_names = {r["name"] for r in all_rows}
    summary = {
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_shards": len(results),
        "n_tensors_headers": len(all_rows),
        "n_tensors_index": len(index_names),
        "index_minus_headers": sorted(index_names - header_names),
        "headers_minus_index": sorted(header_names - index_names),
        "index_metadata": index.get("metadata"),
        "shards": shard_summaries,
        "total_payload_bytes": sum(s["payload_bytes"] for s in shard_summaries),
        "total_header_bytes": sum(s["header_len"] + 8 for s in shard_summaries),
    }
    write_json(DATA_DIR / "headers_summary.json", summary)
    print(
        f"wrote {csv_path} ({len(all_rows)} tensors), "
        f"payload {summary['total_payload_bytes']} bytes"
    )
    if summary["index_minus_headers"] or summary["headers_minus_index"]:
        raise SystemExit("header names do not match the safetensors index")


if __name__ == "__main__":
    main()
