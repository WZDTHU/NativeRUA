#!/usr/bin/env python3
"""Build clean multimodal CPT & RoboDojo SFT shard indices."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path

DATA_ROOT = os.environ.get("NATIVERUA_DATA_ROOT", "./data")

CPT_SOURCES = [
    ("general_vqa_cot", f"{DATA_ROOT}/general_vqa_cot/with_reasoning/train.jsonl"),
    ("libero_demo2code", f"{DATA_ROOT}/libero/demo2code/with_reasoning/all.jsonl"),
    ("libero_teacher_gemini", f"{DATA_ROOT}/libero/teacher_gemini/with_reasoning/all.jsonl"),
    ("robodojo_demo2code", f"{DATA_ROOT}/robodojo/demo2code/with_reasoning/train.jsonl"),
    ("robodojo_teacher", f"{DATA_ROOT}/robodojo/teacher/clean_sft/with_reasoning/train.jsonl"),
    ("robotwin_teacher_train", f"{DATA_ROOT}/robotwin/teacher/with_reasoning/train.jsonl"),
    ("robotwin_teacher_val", f"{DATA_ROOT}/robotwin/teacher/with_reasoning/validation.jsonl"),
    ("robotwin_demo2code_train", f"{DATA_ROOT}/robotwin/demo2code/with_reasoning/train.jsonl"),
    ("robotwin_demo2code_val", f"{DATA_ROOT}/robotwin/demo2code/with_reasoning/validation.jsonl"),
]

def _estimate_row_stats(row):
    text_chars = 0
    n_images = 0
    for m in row.get("prompt", []):
        c = m.get("content", "")
        if isinstance(c, list):
            for p in c:
                if isinstance(p, dict):
                    if p.get("type") == "image":
                        n_images += 1
                    elif p.get("type") == "text":
                        text_chars += len(p.get("text", ""))
        elif isinstance(c, str):
            text_chars += len(c)
        for tc in m.get("tool_calls", []):
            args = tc.get("function", {}).get("arguments", "")
            text_chars += len(args) if isinstance(args, str) else len(json.dumps(args, ensure_ascii=False))
    comp_chars = 0
    for m in row.get("completion", []):
        comp_chars += len(m.get("reasoning_content") or "")
        c = m.get("content", "")
        if isinstance(c, str):
            comp_chars += len(c)
        elif isinstance(c, list):
            comp_chars += sum(len(p.get("text", "")) for p in c if isinstance(p, dict) and p.get("type") == "text")
        for tc in m.get("tool_calls", []):
            args = tc.get("function", {}).get("arguments", "")
            comp_chars += len(args) if isinstance(args, str) else len(json.dumps(args, ensure_ascii=False))
    tools = row.get("tools") or []
    tool_chars = 700 if tools else 0
    est_tokens = int((text_chars + comp_chars + tool_chars) / 3.2) + n_images * 320
    est_sup_tokens = max(1, int(comp_chars / 3.2))
    return est_tokens, est_sup_tokens, n_img if False else n_images

def scan_source(args_tuple):
    src_idx, name, path_str = args_tuple
    path = Path(path_str)
    if not path.is_file():
        raise FileNotFoundError(f"Missing dataset source {name}: {path}")
    rows = []
    skipped = 0
    dropped_cancer = 0
    with path.open("rb") as f:
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.strip():
                continue
            if b"RGB_FEATURE_PROFILES" in line:
                dropped_cancer += 1
                continue
            row = json.loads(line)
            if not row.get("prompt") or not row.get("completion"):
                skipped += 1
                continue
            est_tok, est_sup, n_img = _estimate_row_stats(row)
            rows.append((src_idx, offset, est_tok, est_sup, n_img))
    return src_idx, name, path_str, rows, skipped, dropped_cancer

def write_bundle(out_dir: Path, prefix: str, sources, results, max_est_tokens: int):
    sources_meta = []
    all_entries = []
    for src_idx, name, path_str, rows, skipped, dropped_cancer in results:
        kept = [r for r in rows if r[2] <= max_est_tokens]
        drop_len = len(rows) - len(kept)
        sources_meta.append({
            "src_idx": len(sources_meta),
            "name": name,
            "path": path_str,
            "base_dir": str(Path(path_str).parent),
            "total_rows": len(rows) + dropped_cancer,
            "kept_rows": len(kept),
            "skipped_empty": skipped,
            "dropped_cancer": dropped_cancer,
            "dropped_overlen": drop_len,
            "est_total_tokens": sum(r[2] for r in kept),
            "est_supervised_tokens": sum(r[3] for r in kept),
        })
        new_sidx = len(sources_meta) - 1
        for r in kept:
            all_entries.append((new_sidx, r[1], r[2], r[3], r[4]))
        print(f"  [{prefix}] {name:26s}: kept={len(kept):7,d} (cancer={dropped_cancer}, overlen={drop_len}) | est_tok={sum(r[2] for r in kept)/1e6:6.1f}M | est_sup={sum(r[3] for r in kept)/1e6:5.1f}M", flush=True)

    summary = {
        "total_rows": len(all_entries),
        "est_total_tokens": sum(r[2] for r in all_entries),
        "est_supervised_tokens": sum(r[3] for r in all_entries),
        "max_est_tokens_filter": max_est_tokens,
        "sources": sources_meta,
    }
    (out_dir / f"{prefix}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (out_dir / f"{prefix}_index.json").write_text(json.dumps({"sources": sources_meta, "entries": all_entries}, separators=(",", ":")))
    print(f"WROTE {out_dir / (prefix + '_index.json')} ({len(all_entries):,} rows, est_sup={summary['est_supervised_tokens']/1e6:.1f}M)\n", flush=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-cpt-tokens", type=int, default=32000)
    p.add_argument("--max-sft-tokens", type=int, default=999999)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(i, name, path) for i, (name, path) in enumerate(CPT_SOURCES)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        results = sorted(pool.map(scan_source, jobs), key=lambda x: x[0])
    write_bundle(args.out, "cpt", CPT_SOURCES, results, args.max_cpt_tokens)
    sft_res = [r for r in results if r[1] == "robodojo_teacher"]
    write_bundle(args.out, "sft_clean", [("robodojo_teacher", CPT_SOURCES[4][1])], sft_res, args.max_sft_tokens)

if __name__ == "__main__":
    main()
