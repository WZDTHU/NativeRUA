#!/usr/bin/env python3
"""Held-out counterfactual closed-loop benchmark for Pure-RGB Zero-Detector Native-RUA on `SimTableBackend`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any
import urllib.request

import numpy as np

from .backends.sim_table import SimTableBackend
from .command_gate import CommandGate
from .host_runtime import BimanualHostRuntime
from .qwen_client import QwenVLLMClient
from .run_agent import run_episode


def _read_vllm_prefix_metrics(vllm_url: str) -> tuple[float, float]:
    base = vllm_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    try:
        with urllib.request.urlopen(f"{base}/metrics", timeout=5) as r:
            text = r.read().decode("utf-8", errors="replace")
        q, h = 0.0, 0.0
        for line in text.splitlines():
            if line.startswith("vllm:prefix_cache_queries_total{"):
                q = float(line.rsplit(" ", 1)[-1])
            elif line.startswith("vllm:prefix_cache_hits_total{"):
                h = float(line.rsplit(" ", 1)[-1])
        return q, h
    except Exception:
        return 0.0, 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate held-out counterfactual pure-RGB episodes.")
    ap.add_argument("--vllm-url", default="http://127.0.0.1:18082/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--thinking-policy", default="fast_reflect", choices=["fast_reflect", "native_thinking"])
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=999001)  # Strictly disjoint from training seed 20261209!
    ap.add_argument("--out-dir", default="/dev/shm/tianji_rua_eval")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    client = QwenVLLMClient(args.vllm_url, args.model, temperature=0.25, fast_max_tokens=1024, reflect_max_tokens=2048)

    q0, h0 = _read_vllm_prefix_metrics(args.vllm_url)
    palettes = [(240, 240, 240), (195, 175, 145), (120, 125, 130), (35, 38, 44)]
    results: list[dict[str, Any]] = []

    for i in range(args.episodes):
        table_rgb = palettes[i % len(palettes)]
        cam_off = (round(rng.uniform(-0.025, 0.025), 4), round(rng.uniform(-0.025, 0.025), 4), round(rng.uniform(-0.025, 0.025), 4))
        be = SimTableBackend(calib_rev=f"eval_calib_{i:02d}", table_rgb=table_rgb, camera_offset_m=cam_off)
        for obj in be.objects.values():
            obj.xyz = obj.xyz + np.array([rng.uniform(-0.06, 0.06), rng.uniform(-0.05, 0.05), 0.0])

        obj_key = ["orange_marker", "green_tile", "blue_cup"][i % 3]
        obj_desc = obj_key.replace("_", " ")
        arm = "left" if float(be.objects[obj_key].xyz[1]) >= 0.0 else "right"
        hover_z = 0.08
        target_hover = be.objects[obj_key].xyz + np.array([0.0, 0.0, hover_z])

        rt = BimanualHostRuntime(be, gate=CommandGate(max_stale_versions=2), use_visual_grid=True)
        task = (
            f"Using ONLY calibrated RGB views and pixel grids (zero external detectors), locate the {obj_desc}, "
            f"move the {arm} arm {hover_z:.2f} m directly above it with a dry_run pre-check first, and finish."
        )
        trace = run_episode(
            rt,
            client,
            task,
            max_turns=6,
            thinking_policy=args.thinking_policy,  # type: ignore[arg-type]
            supports_multimodal_tool_receipt=True,
            out_dir=out_dir / f"ep_{i:02d}",
            verbose=False,
        )
        err_mm = float(np.linalg.norm(be._arm_xyz[arm] - target_hover) * 1000.0)
        ok_turns = sum(1 for t in trace.turns if t.get("ok"))
        passed = bool(trace.finished and be.exec_count >= 1 and err_mm <= 15.0)
        row = {
            "ep": i,
            "obj": obj_key,
            "arm": arm,
            "table_rgb": list(table_rgb),
            "finished": trace.finished,
            "exec_count": be.exec_count,
            "turns": len(trace.turns),
            "ok_turns": ok_turns,
            "mean_lat_s": round(trace.total_latency_s / max(1, len(trace.turns)), 3),
            "hover_err_mm": round(err_mm, 2),
            "passed": passed,
        }
        results.append(row)
        print(
            f"[eval {i:02d} | {args.thinking_policy:15s} | {obj_key:13s}] pass={str(passed):5s} "
            f"err={err_mm:6.2f}mm turns={len(trace.turns)} ok={ok_turns}/{len(trace.turns)} lat={row['mean_lat_s']:.2f}s",
            flush=True,
        )

    q1, h1 = _read_vllm_prefix_metrics(args.vllm_url)
    dq, dh = max(0.0, q1 - q0), max(0.0, h1 - h0)
    errs = [r["hover_err_mm"] for r in results]
    summary = {
        "model": args.model,
        "thinking_policy": args.thinking_policy,
        "episodes": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "pass_rate": round(sum(1 for r in results if r["passed"]) / max(1, len(results)), 4),
        "median_err_mm": round(float(np.median(errs)), 2) if errs else None,
        "p95_err_mm": round(float(np.percentile(errs, 95)), 2) if errs else None,
        "mean_turns": round(float(np.mean([r["turns"] for r in results])), 2),
        "mean_turn_latency_s": round(float(np.mean([r["mean_lat_s"] for r in results])), 3),
        "prefix_cache_delta_hits": int(round(dh)),
        "prefix_cache_delta_queries": int(round(dq)),
        "prefix_cache_hit_rate": round(dh / dq, 4) if dq > 0 else 0.0,
        "episodes_detail": results,
    }
    (out_dir / f"eval_summary_{args.thinking_policy}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== EVAL SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes_detail"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
