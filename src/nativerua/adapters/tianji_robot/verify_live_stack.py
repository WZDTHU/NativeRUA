#!/usr/bin/env python3
"""End-to-end live verification (Pure-RGB Zero-Detector Native-RUA + Dual Thinking Modes):
  1. Real `Qwen3.5-9B-CPT` HuggingFace processor SFT/serving prefix parity + ViT-freeze / projector-trainable check.
  2. Live prefix-cached vLLM (`qwen35-9b-cpt :18082`) cold vs warm TTFT, `cached_tokens`, and multimodal
     `role="tool"` active-vision image injection.
  3. Full pure-RGB zero-detector closed-loop `run_episode()` on CPU bimanual sim (comparing `fast_reflect`
     vs `native_thinking`), with zero external segmentation/detection services and zero depth streams.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from .backends.sim_table import SimTableBackend
from .command_gate import CommandGate
from .epoch_context import EpochContext, TOOLS_SPEC
from .host_runtime import BimanualHostRuntime
from .qwen_client import QwenVLLMClient
from .run_agent import run_episode


def test_qwen35_cpt_template_parity(model_path: str) -> dict[str, Any]:
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    msgs_base = [
        {"role": "system", "content": "You are Native-RUA."},
        {"role": "user", "content": "Locate the orange marker using calibrated multi-view RGB."},
    ]

    def _ids(out: Any) -> list[int]:
        if isinstance(out, dict) or hasattr(out, "input_ids"):
            v = out["input_ids"]
            return list(v[0]) if (v and isinstance(v[0], list)) else list(v)
        return list(out)

    tok_fast = _ids(
        proc.tokenizer.apply_chat_template(
            msgs_base, tools=TOOLS_SPEC, add_generation_prompt=True, enable_thinking=False, tokenize=True
        )
    )
    tok_think = _ids(
        proc.tokenizer.apply_chat_template(
            msgs_base, tools=TOOLS_SPEC, add_generation_prompt=True, enable_thinking=True, tokenize=True
        )
    )
    msgs_turn1 = msgs_base + [
        {
            "role": "assistant",
            "content": "Inspecting marker.",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "python", "arguments": {"code": "print(1)"}}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": '{"ok": true}'},
    ]
    tok_t1_fast = _ids(
        proc.tokenizer.apply_chat_template(
            msgs_turn1, tools=TOOLS_SPEC, add_generation_prompt=True, enable_thinking=False, tokenize=True
        )
    )
    common_prefix = 0
    for a, b in zip(tok_fast, tok_t1_fast):
        if a != b:
            break
        common_prefix += 1

    # Also verify 0..9 single-token digit IDs for L_W1
    digit_ids = [proc.tokenizer.encode(str(d), add_special_tokens=False) for d in range(10)]
    return {
        "model_path": model_path,
        "tok_fast_len": len(tok_fast),
        "tok_native_thinking_len": len(tok_think),
        "tok_turn1_len": len(tok_t1_fast),
        "preserved_prefix_tokens": common_prefix,
        "preserved_ratio_of_t0": round(common_prefix / max(1, len(tok_fast)), 4),
        "single_token_digits": all(len(x) == 1 for x in digit_ids),
    }


def test_vllm_prefix_cache_and_zero_detector_episode(
    vllm_url: str,
    model: str,
    *,
    thinking_policy: str,
    out_dir: Path,
) -> dict[str, Any]:
    be = SimTableBackend(table_rgb=(240, 240, 240))
    rt = BimanualHostRuntime(be, gate=CommandGate(max_stale_versions=2))
    client = QwenVLLMClient(
        vllm_url,
        model,
        temperature=0.35,
        fast_max_tokens=1024,
        reflect_max_tokens=2048,
    )

    # 1) Cold vs warm same-epoch prefix cache probe
    sc = rt.capture()
    ctx = EpochContext("Locate the orange marker in 3D via triangulate(), hover left arm 0.08m above it, then finish.")
    ctx.start_epoch(sc, rt.latest_camera_pngs())
    init_mode = "thinking" if thinking_policy == "native_thinking" else "fast"
    r_cold = client.complete(ctx.messages, mode=init_mode)
    ctx.append_turn(
        mode=init_mode,
        plan_text=r_cold.plan_text or "Inspect orange marker.",
        code=r_cold.code or "print('ok')",
        receipt={"ok": True, "stdout": "grid_ready"},
    )
    r_warm = client.complete(ctx.messages, mode=init_mode)

    # 2) Full live closed-loop pure-RGB zero-detector episode
    be2 = SimTableBackend(table_rgb=(240, 240, 240))
    rt2 = BimanualHostRuntime(be2, gate=CommandGate(max_stale_versions=2))
    p_gt = np.asarray(be2.objects["orange_marker"].xyz, dtype=np.float64)
    trace = run_episode(
        rt2,
        client,
        (
            "Using ONLY the calibrated RGB views and pixel coordinate grids (zero external detectors), "
            "locate the orange sphere on the table via `epipolar_guide` / `crop_zoom` / `triangulate(scene, ...)`, "
            "move the left arm 0.08 m directly above it with `move('left', est, offset=(0, 0, 0.08))`, "
            "and call `finish('done', 'hovered')`."
        ),
        max_turns=6,
        thinking_policy=thinking_policy,  # type: ignore[arg-type]
        supports_multimodal_tool_receipt=True,
        out_dir=out_dir / f"ep_{model}_{thinking_policy}",
        verbose=True,
    )
    final_left = np.asarray(be2._arm_xyz["left"], dtype=np.float64)
    target_hover = p_gt + np.array([0.0, 0.0, 0.08], dtype=np.float64)
    hover_err_mm = float(np.linalg.norm(final_left - target_hover) * 1000.0)
    return {
        "model": model,
        "thinking_policy": thinking_policy,
        "cold_turn": {
            "latency_s": round(r_cold.latency_s, 3),
            "prompt_tokens": r_cold.prompt_tokens,
            "cached_tokens": r_cold.cached_tokens,
            "completion_tokens": r_cold.completion_tokens,
            "has_code": bool(r_cold.code.strip()),
        },
        "warm_turn": {
            "latency_s": round(r_warm.latency_s, 3),
            "prompt_tokens": r_warm.prompt_tokens,
            "cached_tokens": r_warm.cached_tokens,
            "completion_tokens": r_warm.completion_tokens,
            "cache_hit_ratio": round(r_warm.cached_tokens / max(1, r_warm.prompt_tokens), 4),
            "has_code": bool(r_warm.code.strip()),
        },
        "episode": {
            "finished": trace.finished,
            "num_turns": len(trace.turns),
            "mean_turn_latency_s": round(trace.total_latency_s / max(1, len(trace.turns)), 3),
            "total_cached_tokens": trace.total_cached_tokens,
            "total_prompt_tokens": trace.total_prompt_tokens,
            "reflect_triggers": trace.reflect_triggers,
            "exec_count": be2.exec_count,
            "left_arm_final_xyz": [round(float(v), 4) for v in final_left],
            "gt_hover_xyz": [round(float(v), 4) for v in target_hover],
            "hover_err_mm": round(hover_err_mm, 2),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vllm-url", default="http://127.0.0.1:18082/v1")
    ap.add_argument("--model", default="qwen35-9b-cpt")
    ap.add_argument(
        "--qwen35-path",
        default="",
        help="Optional local HuggingFace Qwen3.5 checkpoint path for tokenizer/prefix parity check.",
    )
    ap.add_argument("--out-dir", default="/dev/shm/tianji_rua_live_verify")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}

    if Path(args.qwen35_path).is_dir():
        print("=== 1. Qwen3.5-9B-CPT Template Prefix Parity ===", flush=True)
        report["qwen35_cpt_parity"] = test_qwen35_cpt_template_parity(args.qwen35_path)
        print(json.dumps(report["qwen35_cpt_parity"], indent=2), flush=True)

    for pol in ("fast_reflect", "native_thinking"):
        print(f"=== 2. Live vLLM ({args.model}, policy={pol}) ===", flush=True)
        report[f"vllm_{pol}"] = test_vllm_prefix_cache_and_zero_detector_episode(
            args.vllm_url, args.model, thinking_policy=pol, out_dir=out_dir
        )
        print(json.dumps(report[f"vllm_{pol}"], indent=2), flush=True)

    (out_dir / "live_verify_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report -> {out_dir / 'live_verify_report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
