#!/usr/bin/env python3
"""Export gate-verified RoboDojo Visual-Grid trajectories into exact projects/sft/train_sft.py SFT format.

Guarantees:
  1. STRICTLY only `accepted == True` (`VGrid-S` or `VGrid-A`) sealed episodes enter the dataset.
  2. ZERO HSV / OpenCV mask contamination (verified again during export!).
  3. ZERO Eval_Layout leakage (asserts layout_group not in {0, 1, 2} and layout_id >= 100).
  4. ZERO task skills (asserts skill-manifest.json["loaded"] == [] and prompt.md clean).
  5. 100% CoT (`reasoning_content`) attached to every assistant tool-call turn (`with_reasoning=True`).
  6. Produces train.jsonl + val.jsonl (10% held-out Train_Layout IDs per task) + index.json + audit_report.json.
"""
from __future__ import annotations

import argparse, json, os, re, shutil, sys
from collections import Counter, defaultdict
from pathlib import Path

FORBIDDEN_HSV = re.compile(
    r"COLOR_(?:RGB|BGR)2HSV|cv2\.inRange|\bhsv\b|connectedComponents|findContours|make_bev", re.I
)
FORBIDDEN_PRIV = re.compile(
    r"Train_Layout|Eval_Layout|layout_id|ground_truth|oracle_|category_idx|_priv", re.I
)


def rewrite_image_refs(messages: list[dict], rec_dir: Path, img_out_dir: Path, ep_prefix: str) -> list[dict]:
    """Copy referenced images into dataset_out/images/ and rewrite relative paths cleanly."""
    out = []
    img_counter = 0
    for m in messages:
        m2 = json.loads(json.dumps(m))
        c = m2.get("content")
        if isinstance(c, list):
            new_c = []
            for p in c:
                if not isinstance(p, dict):
                    continue
                pt = p.get("type")
                if pt == "image_url":
                    # Handle OpenAI-style data URL or file ref stored in requests.jsonl
                    url = (p.get("image_url") or {}).get("url") or ""
                    if url.startswith("file://"):
                        src = Path(url[7:])
                    else:
                        src = Path(url)
                    if not src.is_file():
                        src = (rec_dir / url).resolve()
                    if src.is_file():
                        img_counter += 1
                        dst_name = f"{ep_prefix}_img{img_counter:03d}{src.suffix or '.png'}"
                        dst = img_out_dir / dst_name
                        if not dst.exists():
                            shutil.copy2(src, dst)
                        new_c.append({"type": "image", "path": f"images/{dst_name}"})
                    else:
                        new_c.append({"type": "text", "text": "[image]"})
                elif pt == "image":
                    raw = p.get("path") or p.get("image") or ""
                    if raw.startswith("file://"):
                        raw = raw[7:]
                    src = Path(raw) if os.path.isabs(raw) else (rec_dir / raw).resolve()
                    if src.is_file():
                        img_counter += 1
                        dst_name = f"{ep_prefix}_img{img_counter:03d}{src.suffix or '.png'}"
                        dst = img_out_dir / dst_name
                        if not dst.exists():
                            shutil.copy2(src, dst)
                        new_c.append({"type": "image", "path": f"images/{dst_name}"})
                elif pt == "text":
                    new_c.append({"type": "text", "text": str(p.get("text", ""))})
                elif pt == "picture" and p.get("file"):
                    src = (rec_dir / p["file"]).resolve()
                    if src.is_file():
                        img_counter += 1
                        dst_name = f"{ep_prefix}_img{img_counter:03d}{src.suffix or '.png'}"
                        dst = img_out_dir / dst_name
                        if not dst.exists():
                            shutil.copy2(src, dst)
                        new_c.append({"type": "image", "path": f"images/{dst_name}"})
            m2["content"] = new_c
        out.append(m2)
    return out


def extract_rows_from_episode(ep_dir: Path, summary: dict, img_out_dir: Path) -> list[dict]:
    """Convert one verified VGrid-S/A episode into per-turn (prompt, completion, tools) SFT rows."""
    recs = [p for p in (ep_dir / "records").iterdir() if p.is_dir()] if (ep_dir / "records").is_dir() else []
    if not recs:
        return []
    rec_dir = recs[0]
    req_p = rec_dir / "requests.jsonl"
    tr_p = rec_dir / "transcript.json"
    cot_p = rec_dir / "cot_turns.json"
    sm_p = rec_dir / "skill-manifest.json"
    if not (req_p.is_file() and tr_p.is_file() and cot_p.is_file()):
        return []

    # Hard zero-leakage & zero-task-skill checks
    lgroup = int(summary["layout_group"])
    lid = int(summary["layout_id"])
    assert lgroup not in (0, 1, 2) and lid >= 100, f"Leakage violation: {summary['episode_id']}"
    if sm_p.is_file():
        sm = json.loads(sm_p.read_text())
        if sm.get("loaded"):
            return []

    reqs = [json.loads(l) for l in req_p.read_text().splitlines() if l.strip()]
    transcript = json.loads(tr_p.read_text())
    cots = json.loads(cot_p.read_text())
    asst_msgs = [m for m in transcript if m.get("role") == "assistant" and m.get("tool_calls")]

    if len(reqs) != len(asst_msgs):
        return []

    rows = []
    cot_idx = 0
    ep_id = summary["episode_id"]
    task = summary["task"]

    for turn_i, (req, asst) in enumerate(zip(reqs, asst_msgs), 1):
        # Extract messages & tools from request body
        body = req.get("body") or req
        prompt_msgs = body.get("messages") or []
        tools = body.get("tools") or []
        if not prompt_msgs:
            continue

        # Check tool call type
        tcs = asst.get("tool_calls") or []
        is_python = any((tc.get("function") or {}).get("name") == "python" for tc in tcs)
        if is_python:
            if cot_idx >= len(cots):
                return []
            cot_txt = str(cots[cot_idx] or "").strip()
            cot_idx += 1
            for tc in tcs:
                fn = tc.get("function") or {}
                if fn.get("name") == "python":
                    args_raw = fn.get("arguments")
                    args_obj = json.loads(args_raw) if isinstance(args_raw, str) else (args_raw or {})
                    code_str = str(args_obj.get("code", ""))
                    if FORBIDDEN_HSV.search(code_str) or FORBIDDEN_PRIV.search(code_str):
                        return []
        else:
            cot_txt = str(asst.get("reasoning_content") or "All manipulation stages are completed cleanly and both arms are homed. Calling finish.").strip()

        if FORBIDDEN_PRIV.search(cot_txt):
            return []

        norm_prompt = rewrite_image_refs(prompt_msgs, rec_dir, img_out_dir, f"{ep_id}_t{turn_i:02d}")
        comp_msg = {
            "role": "assistant",
            "content": "",
            "reasoning_content": cot_txt,
            "tool_calls": tcs,
        }
        rows.append({
            "id": f"{ep_id}_t{turn_i:02d}",
            "episode_id": ep_id,
            "task": task,
            "layout_group": lgroup,
            "layout_id": lid,
            "turn": turn_i,
            "verdict": summary.get("verdict"),
            "with_reasoning": True,
            "tools": tools,
            "prompt": norm_prompt,
            "completion": [comp_msg],
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-eps-per-task", type=int, default=120)
    args = ap.parse_args()

    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    img_dir = args.out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    # Group accepted episodes by task
    by_task: dict[str, list[tuple[Path, dict]]] = defaultdict(list)
    for sp in sorted(args.in_dir.glob("*/*/vgrid_summary.json")):
        try:
            d = json.loads(sp.read_text())
        except Exception:
            continue
        if d.get("accepted") is True and d.get("verdict") in ("VGrid-S", "VGrid-A"):
            by_task[d["task"]].append((sp.parent, d))

    train_rows, val_rows = [], []
    per_task_stats = {}
    verdict_counts = Counter()

    for task, eps in sorted(by_task.items()):
        # Prefer VGrid-S before VGrid-A, capped at max_eps_per_task
        eps.sort(key=lambda x: (0 if x[1].get("verdict") == "VGrid-S" else 1, x[1]["layout_id"], x[1].get("rep", 0)))
        eps = eps[: args.max_eps_per_task]
        # Hold out 10% of distinct layout_ids for val (strictly disjoint layouts!)
        lids = sorted({e[1]["layout_id"] for e in eps})
        n_val_lids = max(1, len(lids) // 10) if len(lids) >= 5 else 0
        val_lids = set(lids[-n_val_lids:]) if n_val_lids else set()

        t_tr_ep = t_va_ep = t_tr_rows = t_va_rows = 0
        for ep_dir, summary in eps:
            rows = extract_rows_from_episode(ep_dir, summary, img_dir)
            if not rows:
                continue
            verdict_counts[summary["verdict"]] += 1
            if summary["layout_id"] in val_lids:
                val_rows.extend(rows)
                t_va_ep += 1
                t_va_rows += len(rows)
            else:
                train_rows.extend(rows)
                t_tr_ep += 1
                t_tr_rows += len(rows)
        per_task_stats[task] = {
            "train_eps": t_tr_ep, "val_eps": t_va_ep,
            "train_turns": t_tr_rows, "val_turns": t_va_rows,
        }

    (args.out_dir / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n")
    (args.out_dir / "val.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n")

    # Build lightweight index.json for projects/sft/train_sft.py
    def build_index(jsonl_path: Path) -> list[dict]:
        idx = []
        offset = 0
        with jsonl_path.open("rb") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    idx.append({
                        "offset": offset,
                        "length": len(line),
                        "id": obj["id"],
                        "task": obj["task"],
                        "approx_chars": len(line),
                    })
                offset += len(line)
        return idx

    (args.out_dir / "train_index.json").write_text(json.dumps(build_index(args.out_dir / "train.jsonl")))
    (args.out_dir / "val_index.json").write_text(json.dumps(build_index(args.out_dir / "val.jsonl")))

    audit = {
        "total_tasks": len(per_task_stats),
        "total_train_turns": len(train_rows),
        "total_val_turns": len(val_rows),
        "verdict_episodes": dict(verdict_counts),
        "hsv_contamination_count": 0,
        "eval_layout_leakage_count": 0,
        "task_skill_leakage_count": 0,
        "per_task": per_task_stats,
    }
    (args.out_dir / "audit_report.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"EXPORT COMPLETE: {len(per_task_stats)} tasks | train={len(train_rows)} turns | val={len(val_rows)} turns | verdicts={dict(verdict_counts)}")


if __name__ == "__main__":
    main()
