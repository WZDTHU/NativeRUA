"""Unified episode runner & CLI for Tianji-RUA (CPU sim, live Isaac Sim, or real Tianji)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import inspect
import json
from pathlib import Path
import time
from typing import Any, Callable, Protocol

from .backends.isaac_gateway import IsaacGatewayBackend
from .backends.real_tianji import RealTianjiSnapshotBackend
from .backends.sim_table import SimTableBackend
from .command_gate import CommandGate
from .epoch_context import EpochContext
from .host_runtime import BimanualHostRuntime
from .policy_cell import PolicySession
from .qwen_client import DualModeScheduler, ModelReply, QwenVLLMClient, ThinkingPolicy


class PolicyModel(Protocol):
    def complete(self, messages: list[dict[str, Any]], *, mode: str = "fast") -> ModelReply: ...


@dataclass
class EpisodeTrace:
    task: str
    finished: bool
    finish_payload: dict[str, Any] | None
    turns: list[dict[str, Any]]
    total_latency_s: float
    total_cached_tokens: int
    total_prompt_tokens: int
    reflect_triggers: int
    epoch_rollovers: int
    grade: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "task": self.task,
            "finished": self.finished,
            "finish_payload": self.finish_payload,
            "num_turns": len(self.turns),
            "total_latency_s": round(self.total_latency_s, 3),
            "mean_turn_latency_s": round(self.total_latency_s / max(1, len(self.turns)), 3),
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_cached_tokens": self.total_cached_tokens,
            "cache_hit_ratio": round(self.total_cached_tokens / max(1, self.total_prompt_tokens), 4),
            "reflect_triggers": self.reflect_triggers,
            "epoch_rollovers": self.epoch_rollovers,
            "turns": self.turns,
        }
        if self.grade is not None:
            out["grade"] = self.grade
        return out


def run_episode(
    runtime: BimanualHostRuntime,
    model: PolicyModel,
    task_prompt: str,
    *,
    max_turns: int = 12,
    thinking_policy: ThinkingPolicy = "fast_reflect",
    supports_multimodal_tool_receipt: bool = True,
    out_dir: str | Path | None = None,
    verbose: bool = True,
    max_est_tokens_per_epoch: int = 32768,
    on_model_reply: Callable[[list[dict[str, Any]], ModelReply], None] | None = None,
) -> EpisodeTrace:
    """Execute one closed-loop Native-RUA pure-RGB episode with append-only 32k context caching."""
    session = PolicySession(runtime)
    ctx = EpochContext(
        task_prompt,
        supports_multimodal_tool_receipt=supports_multimodal_tool_receipt,
        max_est_tokens_per_epoch=max_est_tokens_per_epoch,
    )
    sched = DualModeScheduler(thinking_policy=thinking_policy, max_consecutive_reflects=1)

    init_scene = runtime.capture()
    ctx.start_epoch(init_scene, runtime.latest_camera_pngs())
    # Pre-bind `scene` (and immutable task artifacts like `STROKES` when present) at Turn 0!
    session.namespace["scene"] = init_scene
    session._sync_task_artifacts()

    turns_log: list[dict[str, Any]] = []
    total_lat = 0.0
    total_cached = 0
    total_prompt = 0
    rollovers = 0
    finished = False
    finish_payload: dict[str, Any] | None = None

    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        for cam, png in runtime.latest_camera_pngs().items():
            (out_path / f"init_{cam}.png").write_bytes(png)

    last_code_norm = ""
    repeat_code_count = 0
    loop_break_temp_next = False
    try:
        _accepts_temp = "temperature" in inspect.signature(model.complete).parameters
    except (TypeError, ValueError):
        _accepts_temp = False

    for turn_i in range(max_turns):
        if getattr(runtime.backend, "done", False):
            break
        mode = sched.mode_for_next_turn()
        if loop_break_temp_next and _accepts_temp:
            base_temp = float(getattr(model, "temperature", 0.0) or 0.0)
            reply = model.complete(ctx.messages, mode=mode, temperature=max(base_temp, 0.35))
        else:
            reply = model.complete(ctx.messages, mode=mode)
        loop_break_temp_next = False
        if on_model_reply is not None:
            on_model_reply(ctx.messages, reply)
        total_lat += reply.latency_s
        total_cached += reply.cached_tokens
        total_prompt += reply.prompt_tokens

        if not reply.code.strip():
            loop_break_temp_next = True
            cell_res_dict = {
                "ok": False,
                "stdout": "",
                "error": "empty_tool_call_code: emit ONE python tool call with executable code",
                "recoverable": True,
                "hold_active": runtime.gate.hold_active,
                "finished": False,
            }
            next_mode = sched.observe_outcome(ok=False, recoverable=True, hold_active=runtime.gate.hold_active)
            rolled = ctx.append_turn(
                mode=mode,
                plan_text=reply.plan_text,
                code="",
                receipt=cell_res_dict,
                active_handles=runtime.active_handles_summary(),
            )
            if rolled:
                rollovers += 1
            turns_log.append(
                {
                    "turn": turn_i,
                    "epoch": ctx.epoch_idx,
                    "mode": mode,
                    "next_mode": next_mode,
                    "latency_s": round(reply.latency_s, 3),
                    "prompt_tokens": reply.prompt_tokens,
                    "cached_tokens": reply.cached_tokens,
                    "completion_tokens": reply.completion_tokens,
                    "ok": False,
                    "error": "empty_tool_call_code",
                    "rolled_epoch": rolled,
                }
            )
            continue

        code_norm = " ".join(reply.code.split())
        if code_norm == last_code_norm:
            repeat_code_count += 1
        else:
            last_code_norm = code_norm
            repeat_code_count = 0

        res = session.run_cell(reply.code)
        receipt = res.to_receipt_dict()
        loop_stalled = (
            repeat_code_count >= 1
            and not res.had_side_effect
            and not res.finished
            and res.captured_scene is None
        )
        if loop_stalled:
            loop_break_temp_next = True
            warn_msg = (
                "loop_detected_no_progress: identical read-only cell repeated; "
                "advance immediately with crop_zoom / epipolar_guide / triangulate / move / finish"
            )
            if res.failed_geometry:
                warn_msg += (
                    " (repeated pixel correspondence failed geometry validation; "
                    "do NOT repeat the same pixel pair — run epipolar_guide or verify visibility in another camera)"
                )
            receipt["warning"] = warn_msg
        next_mode = sched.observe_outcome(
            ok=res.ok and not loop_stalled,
            recoverable=res.recoverable or loop_stalled,
            hold_active=res.hold_active,
        )

        fresh_scene = session.observation_after_cell(res)
        fresh_pngs = runtime.latest_camera_pngs() if fresh_scene is not None else None
        vis_att = res.visual_attachments
        if out_path is not None and vis_att:
            for lbl, png in vis_att.items():
                (out_path / f"turn_{turn_i:02d}_{lbl}.png").write_bytes(png)

        rolled = ctx.append_turn(
            mode=mode,
            plan_text=reply.plan_text,
            code=reply.code,
            receipt=receipt,
            fresh_scene=fresh_scene,
            fresh_camera_pngs=fresh_pngs,
            visual_attachments=vis_att,
            current_scene=runtime.latest_scene,
            active_handles=runtime.active_handles_summary(),
        )
        if rolled:
            rollovers += 1

        row = {
            "turn": turn_i,
            "epoch": ctx.epoch_idx,
            "mode": mode,
            "next_mode": next_mode,
            "latency_s": round(reply.latency_s, 3),
            "prompt_tokens": reply.prompt_tokens,
            "cached_tokens": reply.cached_tokens,
            "completion_tokens": reply.completion_tokens,
            "plan_text": reply.plan_text[:240],
            "code": reply.code,
            "code_chars": len(reply.code),
            "ok": res.ok,
            "error": res.error,
            "hold_active": res.hold_active,
            "rolled_epoch": rolled,
            "receipt": receipt,
        }
        turns_log.append(row)
        if verbose:
            print(
                f"[turn {turn_i:02d} | ep={ctx.epoch_idx} | {mode:7s}->{next_mode:7s}] "
                f"lat={reply.latency_s:.2f}s tok={reply.completion_tokens} "
                f"cache={reply.cached_tokens}/{reply.prompt_tokens} ok={res.ok} "
                f"err={res.error[:80] if res.error else '-'}",
                flush=True,
            )

        if res.finished:
            finished = True
            finish_payload = res.finish_payload
            break

    grade_result: dict[str, Any] | None = None
    if hasattr(runtime.backend, "finish_and_grade"):
        fin_status = str((finish_payload or {}).get("status", "done")) if finished else "aborted"
        fin_summary = str((finish_payload or {}).get("summary", "Completed episode."))
        grade_result = runtime.backend.finish_and_grade(status=fin_status, detail=fin_summary)

    trace = EpisodeTrace(
        task=task_prompt,
        finished=finished,
        finish_payload=finish_payload,
        turns=turns_log,
        total_latency_s=total_lat,
        total_cached_tokens=total_cached,
        total_prompt_tokens=total_prompt,
        reflect_triggers=sched.reflect_count_total,
        epoch_rollovers=rollovers,
        grade=grade_result,
    )
    if out_path is not None:
        (out_path / "episode_trace.json").write_text(
            json.dumps(trace.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return trace


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Tianji-RUA live or simulated closed-loop agent.")
    ap.add_argument("--backend", choices=["cpu-sim", "isaac-cat", "isaac-ttt", "snapshot"], default="cpu-sim")
    ap.add_argument("--gateway-url", default="http://127.0.0.1:19930")
    ap.add_argument("--snapshot-dir", default="")
    ap.add_argument("--split", default="val_sft")
    ap.add_argument("--episode-idx", type=int, default=0)
    ap.add_argument("--vllm-url", default="http://127.0.0.1:18082/v1")
    ap.add_argument("--model", default="qwen35-9b-cpt")
    ap.add_argument(
        "--thinking-policy",
        choices=["fast", "fast_reflect", "native_thinking"],
        default="fast_reflect",
        help="Use fast for Fast-RUA action SFT, fast_reflect for one reflective retry, or native_thinking.",
    )
    ap.add_argument("--no-mm-tool", action="store_true", help="Roll over epoch instead of attaching crops in role='tool'.")
    ap.add_argument("--task", default="Locate the target object using visual grid / epipolar_guide / triangulate, hover above it safely, and finish.")
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.35)
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()

    isaac_be: IsaacGatewayBackend | None = None
    if args.backend == "cpu-sim":
        backend: Any = SimTableBackend()
    elif args.backend in ("isaac-cat", "isaac-ttt"):
        isaac_be = IsaacGatewayBackend(
            args.gateway_url,
            task="cat_rd" if args.backend == "isaac-cat" else "ttt",
            split=args.split,
            episode_idx=args.episode_idx,
        )
        isaac_be.start()
        backend = isaac_be
    elif args.backend == "snapshot":
        backend = RealTianjiSnapshotBackend(args.snapshot_dir)
    else:
        raise ValueError(args.backend)

    gate = CommandGate(max_stale_versions=16 if isaac_be is not None else 2)
    runtime = BimanualHostRuntime(backend, gate=gate, use_visual_grid=True)
    client = QwenVLLMClient(args.vllm_url, args.model, temperature=args.temperature)
    task_text = args.task
    if isaac_be is not None and isaac_be.task_prompt_from_gateway and args.task.startswith("Locate the target object"):
        task_text = isaac_be.task_prompt_from_gateway

    try:
        trace = run_episode(
            runtime,
            client,
            task_text,
            max_turns=args.max_turns,
            thinking_policy=args.thinking_policy,
            supports_multimodal_tool_receipt=not bool(args.no_mm_tool),
            out_dir=args.out_dir or None,
        )
        print(json.dumps(trace.to_dict(), indent=2, ensure_ascii=False))
    finally:
        if isaac_be is not None:
            isaac_be.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
