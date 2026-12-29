#!/usr/bin/env python3
"""Graft the 15 official Qwen3.5-9B MTP tensors onto a frozen NativeRUA-9B checkpoint.

Downloads ONLY the 15 `mtp.*` tensors (~487 MB) via HTTP Range requests from
Qwen/Qwen3.5-9B (never downloading the full 18 GB base checkpoint), symlinks the
frozen target `model.safetensors`, and writes a merged `model.safetensors.index.json`.

Because speculative decoding strictly verifies every drafted token against the
exact frozen target checkpoint, grafting the official MTP head is mathematically
lossless with zero weight modification or fine-tuning.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import time
import urllib.request
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

DTYPE_MAP = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
}


def http_get_range(url: str, start: int, end: int, timeout: int = 60) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "curl/8.0", "Range": f"bytes={start}-{end}"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    expected = end - start + 1
    if len(data) != expected:
        raise RuntimeError(f"Range mismatch: got {len(data)} bytes vs expected {expected}")
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description="Graft official Qwen3.5-9B MTP head onto a frozen NativeRUA-9B checkpoint.")
    ap.add_argument("--src", required=True, help="Path to frozen NativeRUA-9B checkpoint directory")
    ap.add_argument("--dst", required=True, help="Output directory for MTP-enabled serving checkpoint")
    ap.add_argument(
        "--base-url",
        default=os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/") + "/Qwen/Qwen3.5-9B/resolve/main",
        help="Base HuggingFace resolve URL for Qwen/Qwen3.5-9B",
    )
    args = ap.parse_args()

    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve()
    dst.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    idx_req = urllib.request.Request(f"{args.base_url}/model.safetensors.index.json", headers={"User-Agent": "curl/8.0"})
    base_idx = json.loads(urllib.request.urlopen(idx_req, timeout=30).read().decode("utf-8"))
    wm = base_idx["weight_map"]

    by_shard: dict[str, list[str]] = {}
    for k, shard in wm.items():
        if "mtp" in k.lower():
            by_shard.setdefault(shard, []).append(k)

    mtp_tensors: dict[str, torch.Tensor] = {}
    total_bytes = 0
    for shard, keys in sorted(by_shard.items()):
        url = f"{args.base_url}/{shard}"
        hdr_len = struct.unpack("<Q", http_get_range(url, 0, 7))[0]
        hdr_json = json.loads(http_get_range(url, 8, 8 + hdr_len - 1).decode("utf-8"))
        data_base = 8 + hdr_len
        for k in sorted(keys):
            meta = hdr_json[k]
            s_off, e_off = meta["data_offsets"]
            nbytes = e_off - s_off
            total_bytes += nbytes
            raw = http_get_range(url, data_base + s_off, data_base + e_off - 1)
            dt = DTYPE_MAP[meta["dtype"]]
            tensor = torch.frombuffer(bytearray(raw), dtype=dt).reshape(meta["shape"]).clone()
            if not torch.isfinite(tensor).all():
                raise RuntimeError(f"Non-finite values in fetched tensor {k}")
            mtp_tensors[k] = tensor
            print(f"  fetched {k:48s} shape={str(list(tensor.shape)):16s} ({nbytes/1e6:.2f} MB)", flush=True)

    mtp_file = dst / "model-00002-of-00002-mtp.safetensors"
    save_file(mtp_tensors, str(mtp_file))
    print(f"Saved {len(mtp_tensors)} MTP tensors ({total_bytes/1e6:.1f} MB) in {time.time()-t0:.1f}s -> {mtp_file}")

    # Collect target shards (single model.safetensors or multi-shard checkpoint)
    src_shards = sorted(src.glob("*.safetensors"))
    if not src_shards:
        raise FileNotFoundError(f"No .safetensors found in {src}")

    new_wm: dict[str, str] = {}
    target_bytes = 0
    for idx, sf in enumerate(src_shards, 1):
        link_name = f"model-{idx:05d}-of-{len(src_shards)+1:05d}.safetensors"
        link_path = dst / link_name
        if link_path.is_symlink() or link_path.exists():
            link_path.unlink()
        link_path.symlink_to(sf)
        target_bytes += sf.stat().st_size
        with safe_open(str(sf), framework="pt") as f:
            for k in f.keys():
                new_wm[k] = link_name

    for k in mtp_tensors:
        new_wm[k] = mtp_file.name

    for fp in src.iterdir():
        if fp.is_file() and not fp.name.endswith(".safetensors") and not fp.name.endswith(".index.json"):
            (dst / fp.name).write_bytes(fp.read_bytes())

    index_obj = {
        "metadata": {"total_size": target_bytes + total_bytes},
        "weight_map": new_wm,
    }
    (dst / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2) + "\n", encoding="utf-8")
    print(f"DONE: {len(new_wm)} total keys ({len(new_wm) - len(mtp_tensors)} target + {len(mtp_tensors)} MTP) at {dst}")


if __name__ == "__main__":
    main()
