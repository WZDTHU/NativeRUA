#!/usr/bin/env python3
"""Native-RUA Live & Read-Only Tianji Marvin M6 Operator (ZERO external segmenters, ZERO edits to NativeRUA).

Supports three modes:
  1) Offline snapshot replay (`--readonly-snapshot /path/to/snap`):
       Zero hardware access; evaluates pure-RGB Qwen3.5-9B-CPT + calibrated geometry on an archived snapshot.
  2) Live read-only station check (`ALLOW_MOTION=0`, default):
       Uses NativeRUA's read-only `tjfx_station_owner.py` + `TianjiSession(profile='joint_observation')`
       inside `parked_preview()` (pauses Workbench 8795 preview temporarily and restores it on exit).
       Captures live 3-camera RealSense RGB (depth disabled) + live 7-DOF encoders + calibrated
       `T_episode_camera`, runs Native-RUA pure-RGB closed-loop inference, and saves `live_triptych.png`
       and `live_3d_overlay.png`. Servos are NEVER enabled; motion is structurally impossible.
  3) Live bimanual execution (`ALLOW_MOTION=1`):
       Wraps NativeRUA's certified `tjfx_action_episode.py --operator-runner` (StationLock, present-hold,
       FCL swept self-collision, natural elbow-out 7-DOF IK, hardware torque guards, `wait_workspace_still`)
       under Native-RUA's `CommandGate` + 4-state receipt + `HOLD` latch.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace
from typing import Any

import numpy as np

from .backends.real_tianji import (
    RealTianjiJointObsBackend,
    RealTianjiLiveBackend,
    RealTianjiSnapshotBackend,
    load_public_strokes,
    verify_joint_torque_snapshot,
)
from .command_gate import CommandGate
from .host_runtime import BimanualHostRuntime
from .qwen_client import QwenVLLMClient, ThinkingPolicy
from .run_agent import run_episode
from .scene_geometry import project_point

TIANJI_ROOT = Path(os.environ.get("TIANJI_ROOT", str(Path.home() / "tianji")))
HARNESS_ROOT = Path(os.environ.get("TIANJI_HARNESS_ROOT", str(TIANJI_ROOT / "NativeRUA")))
MW_ROOT = Path(os.environ.get("TIANJI_MW_ROOT", str(TIANJI_ROOT / "tj_fx_teleop_middleware-main")))
CONSOLE_ROOT = Path(os.environ.get("TIANJI_CONSOLE_ROOT", str(TIANJI_ROOT / "robot-model-console-multibackend")))
WORLD_CALIB = Path(
    os.environ.get("TIANJI_WORLD_CALIB", str(TIANJI_ROOT / "nativerua-tianji-drawing/configs/world-calibration.json"))
).expanduser().resolve()
JOINT_REGION = Path(
    os.environ.get("TIANJI_JOINT_REGION", str(TIANJI_ROOT / "nativerua-tianji-drawing/configs/drawing-joint-region.json"))
)
COLL_YAML = Path(
    os.environ.get("TIANJI_COLL_YAML", str(TIANJI_ROOT / "nativerua-tianji-drawing/configs/drawing-self-collision.yaml"))
)
STATION_PROFILE = Path(
    os.environ.get("TIANJI_STATION_PROFILE", str(TIANJI_ROOT / "configs/station-ready-pose.json"))
).expanduser().resolve()
PROOF_JSON = Path(
    os.environ.get("TIANJI_PROOF_JSON", str(TIANJI_ROOT / "configs/present-hold-proof.json"))
)
V6_OP_DIR = Path(os.environ.get("TIANJI_V6_OP_DIR", str(TIANJI_ROOT / "operators/v6")))
TTT_LIVE_DIR = Path(os.environ.get("TIANJI_TTT_LIVE_DIR", str(TIANJI_ROOT / "operators/live")))


def _optional_task_artifacts(strokes_json: str | Path | None = None) -> dict[str, Any]:
    raw = str(strokes_json).strip() if strokes_json else os.environ.get("TIANJI_RUA_STROKES_JSON", "").strip()
    if not raw:
        return {}
    return {"STROKES": load_public_strokes(Path(raw).expanduser().resolve())}


def _optional_native_gate_config() -> Path | None:
    raw = os.environ.get("TIANJI_NATIVE_GATE_CONFIG", "").strip()
    return Path(raw).expanduser().resolve() if raw else None


def _optional_load_profile() -> tuple[Path, str] | None:
    """Validate an explicit controller `--load-protection` profile when configured.

    TJFX stations without wrist 6-axis F/T (`6ft`) sensors report all-zero `est_cart_fn`, which
    causes `tjfx.loads` to reject ordinary `--load-protection` profiles unless
    paired with a commissioned `--native-gate-config`. Therefore controller-level `--load-protection`
    is explicit opt-in via `TIANJI_LOAD_PROTECTION`; when unset, live motion verifies real 7-axis
    joint-torque telemetry (`fb_joint_sToq`) alongside FCL swept self-collision and joint-region caps.
    """
    raw = os.environ.get("TIANJI_LOAD_PROTECTION", "").strip()
    if not raw:
        return None
    read_profile = importlib.import_module("tjfx.loads").read_profile

    path = Path(raw).expanduser().resolve()
    gate_path = _optional_native_gate_config()
    if gate_path is not None:
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
        protected = gate.get("protected_motion") if isinstance(gate.get("protected_motion"), dict) else {}
        phase = gate.get("phase")
        safety_evidence = protected.get("independent_safety_evidence")
        _, digest = read_profile(path, WORLD_CALIB, gate_phase=phase, safety_evidence=safety_evidence)
    else:
        _, digest = read_profile(path, WORLD_CALIB)
    return path, digest


def _add_tianji_paths() -> None:
    for p in (
        V6_OP_DIR,
        TTT_LIVE_DIR,
        HARNESS_ROOT / "src",
        MW_ROOT / "src",
        MW_ROOT / "python_sdk",
        Path("/tmp/tianji-collision-venv/lib/python3.11/site-packages"),
    ):
        sp = str(p)
        if p.exists() and sp not in sys.path:
            sys.path.insert(0, sp)


def _save_triptych_and_overlay(runtime: BimanualHostRuntime, out_dir: Path, prefix: str = "live") -> dict[str, str]:
    """Render a 3-camera pure-RGB triptych and a 3D estimate reprojection verification overlay."""
    import cv2

    saved: dict[str, str] = {}
    if not runtime._scene_obs or runtime.latest_scene is None:
        return saved
    scene_ref = runtime.latest_scene
    latest_sid = scene_ref.scene_id
    raw_obs = runtime._scene_obs[latest_sid]
    cams = [c for c in ("head", "left_wrist", "right_wrist") if c in raw_obs.rgb_by_cam]
    if not cams:
        return saved

    raw_panels = []
    for cid in cams:
        bgr = cv2.cvtColor(raw_obs.rgb_by_cam[cid], cv2.COLOR_RGB2BGR)
        cv2.putText(bgr, f"{cid} ({scene_ref.calib_rev[:24]})", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        raw_panels.append(bgr)
    h_min = min(p.shape[0] for p in raw_panels)
    resized = [cv2.resize(p, (int(p.shape[1] * h_min / p.shape[0]), h_min)) for p in raw_panels]
    trip_path = out_dir / f"{prefix}_triptych.png"
    cv2.imwrite(str(trip_path), np.hstack(resized))
    saved["triptych"] = str(trip_path)

    palette = [
        (0, 140, 255),
        (0, 220, 80),
        (255, 160, 0),
        (220, 40, 220),
        (255, 220, 0),
        (60, 80, 255),
    ]
    ov_panels = []
    for cid in cams:
        bgr = cv2.cvtColor(raw_obs.rgb_by_cam[cid], cv2.COLOR_RGB2BGR)
        cal = raw_obs.calibs.get(cid)
        if cal is not None:
            for idx, (_eid, est) in enumerate(runtime.gate._estimates.items()):
                if not est.quality_ok or est.xyz_m is None:
                    continue
                uv = project_point(cal, est.xyz_m)
                if uv is None:
                    continue
                u, v = int(round(uv[0])), int(round(uv[1]))
                if 0 <= u < bgr.shape[1] and 0 <= v < bgr.shape[0]:
                    col = palette[idx % len(palette)]
                    cv2.drawMarker(bgr, (u, v), (255, 255, 255), cv2.MARKER_CROSS, 22, 3)
                    cv2.drawMarker(bgr, (u, v), col, cv2.MARKER_CROSS, 18, 2)
                    label = f"{est.estimate_id} [{est.xyz_m[0]:.3f},{est.xyz_m[1]:.3f},{est.xyz_m[2]:.3f}]"
                    cv2.putText(bgr, label, (max(6, u + 8), max(24, v - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 3)
                    cv2.putText(bgr, label, (max(6, u + 8), max(24, v - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1)

        cv2.putText(bgr, f"{cid} (Native-RUA 3D)", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        ov_panels.append(bgr)

    ov_resized = [cv2.resize(p, (int(p.shape[1] * h_min / p.shape[0]), h_min)) for p in ov_panels]
    ov_path = out_dir / f"{prefix}_3d_overlay.png"
    cv2.imwrite(str(ov_path), np.hstack(ov_resized))
    saved["overlay"] = str(ov_path)
    return saved


def run_live_readonly(
    *,
    vllm_url: str,
    model: str,
    task: str,
    thinking_policy: ThinkingPolicy = "fast_reflect",
    supports_mm_tool: bool = True,
    max_turns: int = 8,
    temperature: float = 0.35,
    out_dir: str | None = None,
    capture_only: bool = False,
    strokes_json: str = "",
) -> dict[str, Any]:
    """Live 3-camera RGB + 7-DOF joint read-only check using NativeRUA's `tjfx_station_owner.py`."""
    _add_tianji_paths()
    create_session = importlib.import_module("tjfx.session").create_session
    from nativerua.harness.config import build_settings
    from nativerua.harness.records import Records
    from tic_tac_toe_live import parked_preview

    out_path = Path(out_dir or f"/tmp/tianji_rua_readonly_{time.strftime('%Y%m%d_%H%M%S')}").resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    ready_file = out_path / "station.json"
    ep_dir = out_path / "episode"
    ep_dir.mkdir(parents=True, exist_ok=True)

    owner_env = {**os.environ, "PYTHONPATH": str(HARNESS_ROOT / "src"), "PYTHONNOUSERSITE": "1"}
    owner_cmd = [
        sys.executable,
        str(HARNESS_ROOT / "tools/diagnostics/tjfx_station_owner.py"),
        "--middleware",
        str(MW_ROOT),
        "--console",
        str(CONSOLE_ROOT),
        "--ready-file",
        str(ready_file),
        "--seconds",
        "180",
    ]

    with parked_preview(), ExitStack() as stack:
        owner_log = stack.enter_context((out_path / "owner.log").open("wb"))
        owner = subprocess.Popen(owner_cmd, cwd=HARNESS_ROOT, env=owner_env, stdout=owner_log, stderr=owner_log)
        session = None
        try:
            deadline = time.monotonic() + 40.0
            while not ready_file.exists():
                if owner.poll() is not None or time.monotonic() >= deadline:
                    log_tail = (out_path / "owner.log").read_text(encoding="utf-8", errors="replace")[-1500:]
                    raise RuntimeError(f"tjfx_station_owner did not become ready (rc={owner.poll()}):\n{log_tail}")
                time.sleep(0.15)
            owner_info = json.loads(ready_file.read_text(encoding="utf-8"))
            spec = json.loads((HARNESS_ROOT / "configs/tjfx.joint-rgb.json").read_text(encoding="utf-8"))
            spec["episode_id"] = f"native-rua-ro-{time.strftime('%Y%m%dT%H%M%S')}"
            spec["backend"].update(
                source_id=owner_info["source_id"],
                preview_root=owner_info["root"],
                kinematics_root=str(MW_ROOT),
                world_calibration=str(WORLD_CALIB),
                planning_station=str(STATION_PROFILE),
                joint_region=str(JOINT_REGION),
            )
            model_cfg = json.loads((HARNESS_ROOT / "configs/model.script-only.json").read_text(encoding="utf-8"))
            settings = build_settings(spec, model_cfg, script=str(out_path / "unused_script.py"))
            session = create_session(spec, ep_dir)
            rec = Records(ep_dir / "records", session.info, name=session.record_name())
            session.open(settings, rec, lambda *a, **k: None)

            backend = RealTianjiJointObsBackend(session, task_artifacts=_optional_task_artifacts(strokes_json))
            runtime = BimanualHostRuntime(
                backend,
                gate=CommandGate(table_z_floor_m=0.585, max_stale_versions=2),
                use_visual_grid=True,
            )

            if capture_only:
                scene = runtime.capture()
                images_saved = _save_triptych_and_overlay(runtime, out_path, prefix="live")
                try:
                    torque_health = verify_joint_torque_snapshot(session.snapshot)
                except Exception as exc:
                    torque_health = {"healthy": False, "mode": "joint_torque_7axis", "error": str(exc)}
                return {
                    "mode": "live_readonly_capture_only",
                    "out_dir": str(out_path),
                    "snapshot_dir": str(session.artifacts / f"{session.observations:06d}"),
                    "scene": scene.summary(),
                    "joint_torque_health": torque_health,
                    "saved_images": images_saved,
                }

            client = QwenVLLMClient(
                vllm_url,
                model,
                temperature=temperature,
                fast_max_tokens=1536,
                reflect_max_tokens=2560,
            )
            trace = run_episode(
                runtime,
                client,
                task,
                max_turns=max_turns,
                thinking_policy=thinking_policy,
                supports_multimodal_tool_receipt=supports_mm_tool,
                out_dir=out_path,
            )
            images_saved = _save_triptych_and_overlay(runtime, out_path, prefix="live")
            res = trace.to_dict()
            res["mode"] = "live_readonly_joint_observation"
            res["thinking_policy"] = thinking_policy
            res["out_dir"] = str(out_path)
            res["snapshot_dir"] = str(session.artifacts / f"{session.observations:06d}")
            res["saved_images"] = images_saved
            (out_path / "live_summary.json").write_text(
                json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            return res
        finally:
            if session is not None:
                try:
                    session.close()
                except Exception:
                    pass
            if owner.poll() is None:
                owner.terminate()
            try:
                owner.wait(timeout=15)
            except subprocess.TimeoutExpired:
                owner.kill()


def run_as_action_operator_runner(config_path: Path, episode_dir: Path, mailbox_dir: Path) -> int:
    """Entry point when launched by `NativeRUA/tools/tjfx_action_episode.py --operator-runner`."""
    _add_tianji_paths()
    create_session = importlib.import_module("tjfx.session").create_session
    from nativerua.harness.config import build_settings
    from nativerua.harness.records import Records
    from v6_cat_live_operator import V6LiveRobot, wait_workspace_still

    run_dir = episode_dir.parent
    episode_dir.mkdir(parents=True, exist_ok=True)
    vllm_url = os.environ.get("TIANJI_RUA_VLLM_URL", "http://127.0.0.1:18082/v1")
    model = os.environ.get("TIANJI_RUA_MODEL", "qwen35-9b-cpt")
    thinking_policy: ThinkingPolicy = os.environ.get("TIANJI_RUA_THINKING_POLICY", "fast_reflect")  # type: ignore[assignment]
    supports_mm_tool = os.environ.get("TIANJI_RUA_NO_MM_TOOL", "0") != "1"
    task = os.environ.get(
        "TIANJI_RUA_TASK",
        "Inspect the workspace, localize target objects via visual grid / epipolar_guide / triangulate, execute safely, and finish.",
    )
    max_turns = int(os.environ.get("TIANJI_RUA_MAX_TURNS", "12"))
    temperature = float(os.environ.get("TIANJI_RUA_TEMPERATURE", "0.35"))
    allow_motion = os.environ.get("TIANJI_RUA_ALLOW_MOTION", "0") == "1"

    spec = json.loads(config_path.read_text(encoding="utf-8"))
    model_cfg = json.loads((HARNESS_ROOT / "configs/model.script-only.json").read_text(encoding="utf-8"))
    settings = build_settings(spec, model_cfg, script=str(mailbox_dir))
    session = create_session(spec, episode_dir)
    rec = Records(episode_dir / "records", session.info, name=session.record_name())

    def log(msg: str) -> None:
        print(f"[native_rua_live] {msg}", flush=True)

    result: dict[str, Any] = {
        "schema": "nativerua.episode-result/v1",
        "episode_id": spec.get("episode_id", "native-rua-live"),
        "engine": "Native-RUA",
        "state": "infrastructure_failure",
        "reason": "error",
        "valid": False,
        "actor": {"model_turns": 0, "python_cells": 0, "sdk_calls": 0, "engine": f"native-rua-{model}"},
    }

    try:
        session.open(settings, rec, lambda *a, **k: None)
        if allow_motion:
            load_opt = _optional_load_profile()
            if load_opt is not None:
                _, digest = load_opt
                if session.motion.cfg.get("load_guard_sha256") != digest:
                    raise RuntimeError("The native supervisor has not armed the configured load protection profile.")
                result["protection"] = {"mode": "controller_load_guard", "load_guard_sha256": digest}
                log(f"Protection mode: commissioned controller load-guard (sha256={digest[:12]}...)")
            else:
                if hasattr(session, "_refresh"):
                    session._refresh()
                torque_health = verify_joint_torque_snapshot(session.snapshot)
                result["protection"] = torque_health
                log(
                    "Protection mode: live 7-axis joint-torque guard "
                    f"(left_max={torque_health['arms']['left']['max_abs_nm']:.2f} Nm, "
                    f"right_max={torque_health['arms']['right']['max_abs_nm']:.2f} Nm, "
                    f"endpoint_6ft={torque_health['endpoint_wrench_present']}) "
                    "+ FCL self-collision + joint-region"
                )
        time.sleep(2.0)
        live_robot = V6LiveRobot(session, log)
        stop_flag = run_dir / "stop.flag"
        if allow_motion:
            log("Checking workspace stillness before enabling live motion...")
            if not wait_workspace_still(live_robot, log, stop_flag=stop_flag, deadline=time.monotonic() + 30.0):
                raise RuntimeError("Workspace not still or stop.flag present; aborting motion safely.")

        backend = RealTianjiLiveBackend(
            live_robot,
            allow_motion=allow_motion,
            task_artifacts=_optional_task_artifacts(),
        )
        runtime = BimanualHostRuntime(
            backend,
            gate=CommandGate(table_z_floor_m=0.585, max_stale_versions=2),
            use_visual_grid=True,
        )
        client = QwenVLLMClient(
            vllm_url,
            model,
            temperature=temperature,
            fast_max_tokens=1536,
            reflect_max_tokens=2560,
        )
        trace = run_episode(
            runtime,
            client,
            task,
            max_turns=max_turns,
            thinking_policy=thinking_policy,
            supports_multimodal_tool_receipt=supports_mm_tool,
            out_dir=run_dir,
        )
        images_saved = _save_triptych_and_overlay(runtime, run_dir, prefix="live_motion")

        result["state"] = "finished" if trace.finished else "policy_failure"
        result["reason"] = "finish" if trace.finished else "no_finish"
        result["valid"] = trace.finished and not session.infrastructure_failure
        result["actor"]["model_turns"] = len(trace.turns)
        result["actor"]["python_cells"] = len(trace.turns)
        result["actor"]["sdk_calls"] = live_robot.motion_calls
        result["finish"] = trace.finish_payload
        result["saved_images"] = images_saved
        (rec.dir / "result.json").write_text(
            json.dumps(
                {
                    "profile": "native_joint_control",
                    "end": result["reason"],
                    "errors": [],
                    "cleanup_errors": [],
                    "verdict": session.report(trace.finish_payload),
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (episode_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return 0 if result["valid"] else 1
    except Exception as exc:
        tb = traceback.format_exc()
        log(f"FATAL: {exc}\n{tb}")
        result["reason"] = type(exc).__name__
        result["error"] = {"type": type(exc).__name__, "message": str(exc), "traceback": tb}
        (episode_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return 2
    finally:
        try:
            session.close()
        except Exception:
            pass


def launch_live_motion_via_nativerua(
    *,
    vllm_url: str,
    model: str,
    task: str,
    thinking_policy: ThinkingPolicy = "fast_reflect",
    supports_mm_tool: bool = True,
    max_turns: int = 12,
    temperature: float = 0.35,
    out_dir: str | None = None,
    strokes_json: str = "",
) -> int:
    """Launch live bimanual motion inside NativeRUA's certified `tjfx_action_episode.py` wrapper."""
    _add_tianji_paths()
    from tic_tac_toe_live import parked_preview, read_feedback, require_active_hold, save_new, start_present_hold

    load_opt = _optional_load_profile()
    gate_path = _optional_native_gate_config()
    if gate_path is not None and load_opt is None:
        raise ValueError("TIANJI_NATIVE_GATE_CONFIG requires TIANJI_LOAD_PROTECTION to be set.")
    run_out = Path(out_dir or f"/tmp/tianji_rua_motion_{time.strftime('%Y%m%d_%H%M%S')}").resolve()
    run_out.mkdir(mode=0o700, parents=True, exist_ok=True)
    repo_root = str(Path(__file__).resolve().parents[1])

    env = {
        **os.environ,
        "PYTHONPATH": f"{repo_root}:/tmp/tianji-collision-venv/lib/python3.11/site-packages",
        "NATIVERUA_TJFX_SMOOTH": "1",
        "NATIVERUA_TJFX_VEL_RATIO": os.environ.get("NATIVERUA_TJFX_VEL_RATIO", "10"),
        "NATIVERUA_TJFX_ACC_RATIO": os.environ.get("NATIVERUA_TJFX_ACC_RATIO", "10"),
        "NATIVERUA_TJFX_MAX_VEL_DEG_S": os.environ.get("NATIVERUA_TJFX_MAX_VEL_DEG_S", "40"),
        "OMP_NUM_THREADS": "1",
        "TIANJI_RUA_VLLM_URL": vllm_url,
        "TIANJI_RUA_MODEL": model,
        "TIANJI_RUA_THINKING_POLICY": thinking_policy,
        "TIANJI_RUA_NO_MM_TOOL": "0" if supports_mm_tool else "1",
        "TIANJI_RUA_TASK": task,
        "TIANJI_RUA_MAX_TURNS": str(max_turns),
        "TIANJI_RUA_TEMPERATURE": str(temperature),
        "TIANJI_RUA_ALLOW_MOTION": "1",
        "TIANJI_WORLD_CALIB": str(WORLD_CALIB),
    }
    if load_opt is not None:
        env["TIANJI_LOAD_PROTECTION"] = str(load_opt[0])
    else:
        env.pop("TIANJI_LOAD_PROTECTION", None)
    if gate_path is not None:
        env["TIANJI_NATIVE_GATE_CONFIG"] = str(gate_path)
    else:
        env.pop("TIANJI_NATIVE_GATE_CONFIG", None)
    resolved_strokes = strokes_json.strip() or os.environ.get("TIANJI_RUA_STROKES_JSON", "").strip()
    if resolved_strokes:
        env["TIANJI_RUA_STROKES_JSON"] = str(Path(resolved_strokes).expanduser().resolve())
    else:
        env.pop("TIANJI_RUA_STROKES_JSON", None)

    runner_script = Path(__file__).resolve().with_name("real_tianji_runner.py")

    with parked_preview():
        start_present_hold(SimpleNamespace(root=TIANJI_ROOT, out=run_out, present_hold_proof=PROOF_JSON))
        report = read_feedback(TIANJI_ROOT)
        save_new(run_out / "control-admission.json", report)
        require_active_hold(report)

        cmd = [
            sys.executable,
            str(HARNESS_ROOT / "tools/tjfx_action_episode.py"),
            *(["--station-profile", str(STATION_PROFILE)] if os.environ.get("TIANJI_STATION_PROFILE") else []),
            "--world-calibration",
            str(WORLD_CALIB),
            *(["--load-protection", str(load_opt[0])] if load_opt is not None else []),
            *(["--native-gate-config", str(gate_path)] if gate_path is not None else []),
            "--joint-region",
            str(JOINT_REGION),
            "--self-collision-config",
            str(COLL_YAML),
            "--out",
            str(run_out / "episode"),
            "--operator-runner",
            str(runner_script),
            "--instruction",
            task,
            "--require-gripper",
            "--enable-native-actions",
            "--max-turns",
            str(max_turns),
            "--seconds",
            "600",
        ]
        res = subprocess.run(cmd, cwd=TIANJI_ROOT, env=env, check=False)
        return int(res.returncode)


def main() -> int:
    if len(sys.argv) == 5 and sys.argv[1] == "--operator-runner-args":
        return run_as_action_operator_runner(Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve(), Path(sys.argv[4]).resolve())

    ap = argparse.ArgumentParser(description="Native-RUA Real Tianji Operator (pure RGB, zero external detectors).")
    ap.add_argument("--readonly-snapshot", default="", help="Run read-only against a saved NativeRUA snapshot dir.")
    ap.add_argument("--capture-only", action="store_true", help="Live read-only capture + save triptych without calling vLLM.")
    ap.add_argument("--vllm-url", default=os.environ.get("TIANJI_RUA_VLLM_URL", "http://127.0.0.1:18082/v1"))
    ap.add_argument("--model", default=os.environ.get("TIANJI_RUA_MODEL", "qwen35-9b-cpt"))
    ap.add_argument(
        "--thinking-policy",
        choices=["fast", "fast_reflect", "native_thinking"],
        default=os.environ.get("TIANJI_RUA_THINKING_POLICY", "fast_reflect"),
    )
    ap.add_argument("--no-mm-tool", action="store_true", default=os.environ.get("TIANJI_RUA_NO_MM_TOOL") == "1")
    ap.add_argument(
        "--task",
        default=os.environ.get(
            "TIANJI_RUA_TASK",
            "Inspect the three calibrated visual-grid camera views (zero external detectors). Use crop_zoom / epipolar_guide if needed and triangulate() to measure the 3D coordinates of the main tabletop objects, then finish.",
        ),
    )
    ap.add_argument("--allow-motion", action="store_true", default=os.environ.get("TIANJI_RUA_ALLOW_MOTION") == "1")
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.35)
    ap.add_argument("--strokes-json", default=os.environ.get("TIANJI_RUA_STROKES_JSON", ""))
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()
    if args.allow_motion and (args.capture_only or args.readonly_snapshot):
        ap.error("a read-only capture or snapshot cannot be combined with live motion")

    out_dir = args.out_dir or f"/tmp/tianji_rua_real_{time.strftime('%Y%m%d_%H%M%S')}"

    if args.readonly_snapshot:
        backend = RealTianjiSnapshotBackend(
            args.readonly_snapshot,
            task_artifacts=_optional_task_artifacts(args.strokes_json),
        )
        runtime = BimanualHostRuntime(backend, gate=CommandGate(max_stale_versions=2), use_visual_grid=True)
        client = QwenVLLMClient(
            args.vllm_url,
            args.model,
            temperature=args.temperature,
            fast_max_tokens=1536,
            reflect_max_tokens=2560,
        )
        trace = run_episode(
            runtime,
            client,
            args.task,
            max_turns=args.max_turns,
            thinking_policy=args.thinking_policy,
            supports_multimodal_tool_receipt=not bool(args.no_mm_tool),
            out_dir=out_dir,
        )
        saved = _save_triptych_and_overlay(runtime, Path(out_dir), prefix="snap")
        out = trace.to_dict()
        out["thinking_policy"] = args.thinking_policy
        out["saved_images"] = saved
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    if args.allow_motion:
        return launch_live_motion_via_nativerua(
            vllm_url=args.vllm_url,
            model=args.model,
            task=args.task,
            thinking_policy=args.thinking_policy,
            supports_mm_tool=not args.no_mm_tool,
            max_turns=args.max_turns,
            temperature=args.temperature,
            out_dir=out_dir,
            strokes_json=args.strokes_json,
        )

    result = run_live_readonly(
        vllm_url=args.vllm_url,
        model=args.model,
        task=args.task,
        thinking_policy=args.thinking_policy,
        supports_mm_tool=not bool(args.no_mm_tool),
        max_turns=args.max_turns,
        temperature=args.temperature,
        out_dir=out_dir,
        capture_only=args.capture_only,
        strokes_json=args.strokes_json,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
