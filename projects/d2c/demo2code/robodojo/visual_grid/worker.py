#!/usr/bin/env python3
"""Single-GPU Hot Multi-Episode Visual-Grid Collector on NativeRUA-main.

Enforces:
  - Strictly NativeRUA-main (zero task skills, skills=False, ladder=False, depth=False)
  - Strictly zero Eval_Layout leakage (assert_strict_train_layout + SHA256 check)
  - Live zero-leakage simulator oracle hook (NATIVERUA_ORACLE_STATE_DIR)
  - Automated gate.py verdict + integrity.seal_run per episode
"""
from __future__ import annotations

import argparse, copy, hashlib, json, os, shutil, sys, time, traceback
from pathlib import Path

WT = Path(__file__).resolve().parents[5]
VGRID_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(VGRID_DIR), str(WT), str(WT / "src"), str(WT / "projects" / "d2c")]

os.environ.setdefault("NATIVERUA_MODEL_API_KEY", "EMPTY")

from nativerua.adapters.robodojo.session import NativeRoboDojoSession
from nativerua.core.files import save_json
from nativerua.core.memory.session import MemorySession
from nativerua.harness.config import build_settings
from nativerua.harness.episode import HarnessEpisode
from demo2code.integrity import seal_run

from .hot_backend import HotBackend, InProcessNativeAdapter, collect_eval_hashes, assert_strict_train_layout
from .client import OracleVGridModelClient
from . import gate as vgrid_gate
from .handlers import make_handler

TRAIN_CLEAN_DIR = Path(os.environ.get("ROBODOJO_TRAIN_CLEAN_DIR", "./data/Train_Layout/200"))
TRAIN_RAND_DIR = Path(os.environ.get("ROBODOJO_TRAIN_RAND_DIR", "./data/Train_Layout/50000"))
EVAL_BOOT_DIR = Path(os.environ.get("ROBODOJO_EVAL_LAYOUT_ROOT", str(Path(os.environ.get("ROBODOJO_ROOT", "./RoboDojo")) / "Assets/Eval_Layout/RoboDojo/arx_x5"))) / "0"


def resolve_train_layouts(task: str, layout_ids: list[int] | None) -> tuple[int, list[tuple[int, Path]]]:
    if task.endswith("_random"):
        lgroup = 50000
        root = TRAIN_RAND_DIR
    else:
        lgroup = 100
        root = TRAIN_CLEAN_DIR
    avail = {}
    for p in sorted(root.glob(f"{task}_*.json")):
        try:
            lid = int(p.stem.rsplit("_", 1)[1])
            avail[lid] = p
        except Exception:
            pass
    if layout_ids:
        out = [(lid, avail[lid]) for lid in layout_ids if lid in avail]
    else:
        out = sorted(avail.items())
    return lgroup, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--layouts", default="", help="Comma-separated layout IDs (empty = all)")
    ap.add_argument("--reps", default="0", help="Comma-separated rep indices per layout, e.g. 0 or 0,1,2")
    ap.add_argument("--gpu-uuid", required=True)
    ap.add_argument("--gpu-slot", type=int, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--budget-s", type=int, default=420)
    args = ap.parse_args()

    req_lids = [int(x.strip()) for x in args.layouts.split(",") if x.strip()]
    reps = [int(x.strip()) for x in args.reps.split(",") if x.strip()]
    lgroup, pairs = resolve_train_layouts(args.task, req_lids or None)
    assert pairs, f"No Train_Layout files found for {args.task} (req={req_lids})"

    eval_hashes = collect_eval_hashes(args.task)
    # Also check base task eval hashes for _random tasks
    if args.task.endswith("_random"):
        eval_hashes |= collect_eval_hashes(args.task[:-7])

    # Pre-validate every layout before booting simulator!
    validated_cases = []
    for lid, lpath in pairs:
        digest = assert_strict_train_layout(args.task, lgroup, lid, str(lpath), eval_hashes)
        validated_cases.append((lid, lpath, digest))

    oracle_dir = Path("/tmp") / f"vgrid_oracle_{os.getpid()}_s{args.gpu_slot}"
    shutil.rmtree(oracle_dir, ignore_errors=True)
    oracle_dir.mkdir(parents=True, exist_ok=True)
    os.environ["NATIVERUA_ORACLE_STATE_DIR"] = str(oracle_dir)

    cache_base = Path("/tmp") / f"nativerua_vgrid_cache_s{args.gpu_slot}"
    cache_base.mkdir(parents=True, exist_ok=True)
    (cache_base / "ov_global_data").mkdir(parents=True, exist_ok=True)
    shutil.rmtree(cache_base / "hot", ignore_errors=True)
    (cache_base / "hot").mkdir(parents=True, exist_ok=True)

    base_spec = json.loads((WT / "configs" / "robodojo.json").read_text(encoding="utf-8"))
    base_spec["backend"]["source"] = os.environ.get("ROBODOJO_ROOT", "./RoboDojo")
    if os.environ.get("ROBODOJO_PYTHON"):
        base_spec["backend"]["python"] = os.environ["ROBODOJO_PYTHON"]
    if os.environ.get("ROBODOJO_LIB_DIR"):
        base_spec["backend"]["library_dirs"] = [os.environ["ROBODOJO_LIB_DIR"]]
    base_spec["backend"]["gpu_uuid"] = args.gpu_uuid
    base_spec["backend"]["depth"] = False
    base_spec["backend"]["cache_root"] = str(cache_base / "hot")
    base_spec["backend"]["derived_cache_root"] = str(cache_base / "derived")
    base_spec["task"] = {"name": args.task}

    # Boot EvalEnv with group 0 metadata ONLY so SeedManager initializes; reset() immediately loads Train_Layout!
    boot_spec = copy.deepcopy(base_spec)
    boot_spec["episode_id"] = f"boot_vgrid_{args.task}_s{args.gpu_slot}"
    boot_spec["init"] = {"layout_group": 0, "layout_id": 0}
    boot_dir = args.out_dir / "_boot" / f"{os.uname().nodename}_{args.task}_s{args.gpu_slot}_{os.getpid()}"

    model_cfg = {
        "api": "openai",
        "api_base": "http://127.0.0.1:0/v1",
        "base_url": "http://127.0.0.1:0/v1",
        "model": "vgrid-oracle",
        "api_key": "EMPTY",
        "api_key_env": "NATIVERUA_MODEL_API_KEY",
        "context_window_tokens": 65536,
        "max_tokens": 8192,
        "temperature": 0.0,
        "tool_choice": "required",
        "retries": 1,
        "compact_progress_history": True,
        "deduplicate_images": True,
        "request_timeout_s": 120.0,
        "enable_thinking": True,
        "reasoning_in_history": False,
        "record_actor_requests": True,
    }

    print(f"[vgrid {args.task} s{args.gpu_slot}] Booting HotBackend for {len(validated_cases)} layouts x {len(reps)} reps...", flush=True)
    hot_backend = HotBackend(boot_spec, boot_dir)
    hot_backend.install_articulation_pool([p for _, p, _ in validated_cases])

    n_pass = 0
    n_total = 0
    try:
        for lid, lpath, digest in validated_cases:
            for rep in reps:
                ep_id = f"{args.task}_g{lgroup}_l{lid:05d}_r{rep}"
                ep_dir = args.out_dir / args.task / ep_id
                sum_p = ep_dir / "vgrid_summary.json"
                if sum_p.is_file():
                    try:
                        prev = json.loads(sum_p.read_text())
                        if prev.get("accepted") is True:
                            print(f"[vgrid {args.task}] SKIP already accepted {ep_id} ({prev.get('verdict')})", flush=True)
                            continue
                    except Exception:
                        pass
                if ep_dir.exists():
                    shutil.rmtree(ep_dir, ignore_errors=True)
                ep_dir.mkdir(parents=True, exist_ok=True)
                n_total += 1

                spec = copy.deepcopy(base_spec)
                spec["episode_id"] = ep_id
                spec["task"] = {"name": args.task}
                spec["init"] = {
                    "layout_path": str(lpath.resolve()),
                    "sha256": digest,
                    "layout_group": lgroup,
                    "layout_id": lid,
                }
                spec["backend"]["rgb_transport"] = "inline"
                spec["harness"]["skills"] = False
                spec["harness"]["ladder"] = False
                spec["harness"]["local_segmentation"] = True
                spec["harness"]["max_model_turns"] = int(args.max_turns)
                spec["harness"]["actor_wall_timeout_s"] = int(args.budget_s)
                spec["harness"]["python_timeout_s"] = 300
                spec["harness"]["stagnation_mode"] = "enforce"

                save_json(ep_dir / "run.json", {
                    "engine": "NativeRUA",
                    "vgrid_version": "v2.0",
                    "episode_spec": spec,
                    "model": model_cfg,
                })

                settings = build_settings(spec, model_cfg, None)
                t0 = time.monotonic()
                session = wrapped = episode = client_ref = None
                summary = {
                    "episode_id": ep_id, "task": args.task, "layout_group": lgroup,
                    "layout_id": lid, "rep": rep, "accepted": False, "verdict": "REJECT",
                }
                try:
                    hot_backend.prepare_episode(spec, ep_dir / "native")
                    adapter = InProcessNativeAdapter(hot_backend)
                    reset_out = adapter.call("reset", init_ref=spec["init"])
                    session = NativeRoboDojoSession(adapter, reset_out, ep_dir / "bridge", close_native=False)
                    wrapped = MemorySession(session, ep_id)

                    handler = make_handler(args.task, layout_id=lid, rep=rep)
                    client_holder = {}
                    def _factory(*a, **kw):
                        mcfg = kw.get("model_config") or (a[0] if a and isinstance(a[0], dict) else model_cfg)
                        c = OracleVGridModelClient(mcfg, episode_id=ep_id, task=args.task, oracle_dir=oracle_dir, handler=handler)
                        client_holder["c"] = c
                        return c

                    episode = HarnessEpisode(
                        wrapped, settings, ep_dir / "records",
                        model_config=dict(model_cfg), model_factory=_factory,
                    )
                    episode.run()
                    client_ref = client_holder.get("c")

                    # Sync native private-outcome into records/private-outcome.json and records/result.json
                    rec_dir = episode.rec.dir
                    bridge_po = session.private_outcome_path
                    native_po = json.loads(bridge_po.read_text(encoding="utf-8")) if bridge_po.is_file() else {}
                    rec_res_p = rec_dir / "result.json"
                    upstream = json.loads(rec_res_p.read_text(encoding="utf-8")) if rec_res_p.is_file() else {}
                    is_ok = native_po.get("success") is True
                    rec_po = {
                        "success": native_po.get("success"),
                        "finished": episode.end in {"finish", "episode_over"},
                        "task": upstream.get("task", args.task),
                        "seed": upstream.get("seed", lgroup),
                        "layout": upstream.get("layout", lid),
                        "step": upstream.get("step"),
                        "score": native_po.get("score"),
                        "terminal_reason": native_po.get("terminal_reason"),
                        "counters": native_po.get("counters"),
                    }
                    save_json(rec_dir / "private-outcome.json", rec_po)
                    upstream["success"] = is_ok
                    upstream["score"] = float(native_po.get("score") or 0.0)
                    if isinstance(upstream.get("verdict"), dict):
                        upstream["verdict"]["success"] = native_po.get("success")
                        upstream["verdict"]["score"] = native_po.get("score")
                    rec_res_p.write_text(json.dumps(upstream, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

                    # Save aligned CoT turns matching cells.jsonl
                    if client_ref is not None:
                        cells_n = len([l for l in (rec_dir / "cells.jsonl").read_text().splitlines() if l.strip()]) if (rec_dir / "cells.jsonl").is_file() else 0
                        cots = client_ref.cot_turns[:cells_n]
                        save_json(rec_dir / "cot_turns.json", cots)

                    # Verify zero task skills loaded
                    sm_p = rec_dir / "skill-manifest.json"
                    sm = json.loads(sm_p.read_text()) if sm_p.is_file() else {}
                    skills_clean = (sm.get("loaded") == [])

                    # Write canonical outer ep_dir/result.json required by seal_run
                    save_json(ep_dir / "result.json", {
                        "episode_id": ep_id,
                        "task": args.task,
                        "valid": True,
                        "state": "finished" if episode.end in {"finish", "episode_over"} else "policy_failure",
                        "reason": str(episode.end),
                        "private_outcome_ref": str(rec_dir / "private-outcome.json"),
                        "upstream_result_ref": str(rec_res_p),
                        "actor": {"model_turns": episode.turns, "python_cells": episode.cells, "engine": "NativeRUA"},
                    })
                    # Seal run if success
                    sealed = False
                    if is_ok and skills_clean:
                        try:
                            seal_run(ep_dir, {
                                "dataset": "RoboDojo_visual_grid",
                                "version": "v2.0",
                                "task": args.task,
                                "episode": ep_id,
                                "layout_id": lid,
                                "layout_group": lgroup,
                                "rep": rep,
                            })
                            sealed = True
                        except Exception as se:
                            summary["seal_error"] = str(se)

                    gate = vgrid_gate.check_record(rec_dir, args.task)
                    accepted = (gate["verdict"] in ("VGrid-S", "VGrid-A")) and skills_clean and sealed
                    if accepted:
                        n_pass += 1
                    summary.update(
                        accepted=accepted,
                        verdict=gate["verdict"],
                        reasons=gate["reasons"],
                        success=is_ok,
                        score=float(native_po.get("score") or 0.0),
                        turns=gate.get("turns"),
                        final_step=gate.get("final_step"),
                        step_lim=gate.get("step_lim"),
                        max_turn_bytes=gate.get("max_turn_bytes"),
                        total_bytes=gate.get("total_bytes"),
                        skills_clean=skills_clean,
                        sealed=sealed,
                        elapsed_s=round(time.monotonic() - t0, 1),
                    )
                except Exception as exc:
                    summary["error"] = {"type": type(exc).__name__, "message": str(exc), "tb": traceback.format_exc()[-1000:]}
                    summary["elapsed_s"] = round(time.monotonic() - t0, 1)
                finally:
                    if wrapped is not None:
                        try: wrapped.close()
                        except Exception: pass
                    elif session is not None:
                        try: session.close()
                        except Exception: pass
                    shutil.rmtree(ep_dir / "native", ignore_errors=True)
                    shutil.rmtree(ep_dir / "bridge", ignore_errors=True)
                    try: (oracle_dir / f"{ep_id}.json").unlink(missing_ok=True)
                    except Exception: pass
                save_json(sum_p, summary)
                print(
                    f"[vgrid {args.task}] {ep_id}: {summary['verdict']} acc={summary['accepted']} "
                    f"sr={summary.get('success')} sc={summary.get('score',0):.2f} "
                    f"turns={summary.get('turns')} step={summary.get('final_step')}/{summary.get('step_lim')} "
                    f"maxB={summary.get('max_turn_bytes')} totB={summary.get('total_bytes')} "
                    f"reasons={summary.get('reasons')} ({summary['elapsed_s']}s)",
                    flush=True,
                )
    finally:
        shutil.rmtree(getattr(hot_backend, "kit_cache", None) or "", ignore_errors=True)
        shutil.rmtree(cache_base / "hot", ignore_errors=True)
        shutil.rmtree(boot_dir, ignore_errors=True)
        shutil.rmtree(oracle_dir, ignore_errors=True)

    print(f"[vgrid {args.task} s{args.gpu_slot}] FINISHED {n_pass}/{n_total} accepted!", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
