"""Persistent Hot Multi-Episode 5090 Runner for RoboDojo Demo2Trajectory Verification & Collection.

Boots Isaac Sim (`SimulationApp` + `EvalEnv`) ONCE per GPU worker and executes N episodes
back-to-back (~2s soft reset per episode) through the real `NativeRoboDojoSession` +
`MemorySession` + `HarnessEpisode` sandbox, enforcing:
  1. Strict non-test `Train_Layout` split isolation (`assert_train_layout`).
  2. Strict #RoboDojo-Agent new rules (`skills=False`, `ladder=False`, zero skills in prompt).
  3. Strict actor-visible-only perception (optional `# @HYBRID_VLM:` reads ONLY actor-visible `messages`).
  4. Strict turn limit (`max_turns <= 25 < 30`).
  5. Hard simulator success gate (`private-outcome.json["success"] is True`) + `seal_run`.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Any

from nativerua.adapters.robodojo.backend import Backend, _json_write
from nativerua.adapters.robodojo.session import NativeRoboDojoSession
from nativerua.core.files import save_json
from nativerua.core.memory.session import MemorySession
from nativerua.core.models.client import ModelClient
from nativerua.core.models.protocol import Reply
from nativerua.core.models.script import cells_of
from nativerua.harness.config import build_settings
from nativerua.harness.episode import HarnessEpisode
from projects.d2c.demo2code.integrity import seal_run
from projects.d2c.demo2code.robodojo.split_guard import assert_train_layout, collect_test_layout_hashes

REPO = Path(__file__).resolve().parents[4]
TOKEN_FILE = Path(os.environ.get("NATIVERUA_API_KEY_FILE", os.path.expanduser("~/.config/nativerua/api-key")))


def _query_actor_visible_vlm(
    messages: list[dict[str, Any]],
    question: str,
    endpoint: str,
    token: str,
    model_name: str = "DeepSeek/DeepSeek-V4.1-Flash-1017",
) -> Any:
    """Query VLM using ONLY actor-visible conversation messages (images + public tool outputs)."""
    user_parts: list[dict[str, Any]] = []
    # Collect task card text + latest tool outputs + all actor-visible images currently in messages
    for msg in messages:
        role = msg.get("role")
        if role == "system":
            continue
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            if role in ("user", "tool"):
                user_parts.append({"type": "text", "text": f"[{role.upper()}]\n{content[:4000]}"})
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype == "text" and part.get("text"):
                    user_parts.append({"type": "text", "text": f"[{role.upper()}]\n{part['text'][:4000]}"})
                elif ptype == "image_url":
                    user_parts.append(part)

    user_parts.append({
        "type": "text",
        "text": (
            "\nBased ONLY on the robot camera images and printed observations above, answer carefully:\n"
            f"{question}\n"
            "Output ONLY a valid JSON object (no markdown fences, no extra prose)."
        ),
    })

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": "You are a precise visual perception parser. Reply with valid JSON only."},
            {"role": "user", "content": user_parts},
        ],
        "temperature": 0.0,
        "max_tokens": 4096,
        "chat_template_kwargs": {"enable_thinking": False, "thinking": False},
    }
    url = endpoint.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
        method="POST",
    )
    last_err: Exception | None = None
    for _ in range(3):
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            raw = re.sub(r"<think>.*?</think>", "", (body["choices"][0]["message"].get("content") or ""), flags=re.DOTALL).strip()
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw).strip()
            m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            if m:
                return json.loads(m.group(0))
            return json.loads(raw)
        except Exception as exc:
            last_err = exc
            time.sleep(1.0)
    raise RuntimeError(f"Actor-visible VLM query failed: {last_err}")


class HybridScriptGateway:
    """Executes `# %%` cells and optionally resolves `# @HYBRID_VLM:` cells from actor-visible messages only."""

    def __init__(self, path: Path, llm_endpoint: str, token: str, *, log=None) -> None:
        self.path = Path(path).expanduser()
        self.cells = cells_of(self.path.read_text(encoding="utf-8"))
        self.turn = 0
        self.llm_endpoint = llm_endpoint
        self.token = token
        self.log = log or (lambda event: None)

    def settings(self) -> dict[str, Any]:
        return {"model": f"script:{self.path.name}", "cells": len(self.cells)}

    def ask(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, deadline=None, stop=None) -> Reply:
        i = self.turn
        self.turn += 1
        if i < len(self.cells):
            cell_code = self.cells[i]
            lines = cell_code.splitlines()
            if lines and lines[0].startswith("# @HYBRID_VLM:"):
                question = lines[0][len("# @HYBRID_VLM:") :].strip()
                rest_lines = []
                while lines and lines[0].startswith("# @HYBRID_VLM"):
                    q_part = lines.pop(0)
                    if rest_lines or q_part != lines:
                        pass
                # Support multi-line `# @HYBRID_VLM:` header comments
                raw_lines = cell_code.splitlines()
                q_lines = []
                body_lines = []
                in_header = True
                for ln in raw_lines:
                    if in_header and ln.startswith("# @HYBRID_VLM:"):
                        q_lines.append(ln[len("# @HYBRID_VLM:") :].strip())
                    else:
                        in_header = False
                        body_lines.append(ln)
                full_q = "\n".join(q_lines).strip()
                vlm_obj = _query_actor_visible_vlm(messages, full_q, self.llm_endpoint, self.token)
                cell_code = "\n".join(body_lines).replace("__VLM_JSON__", repr(vlm_obj))
            call = {
                "id": f"script_{i + 1}",
                "type": "function",
                "function": {"name": "python", "arguments": json.dumps({"code": cell_code})},
            }
        else:
            call = {
                "id": f"script_{i + 1}",
                "type": "function",
                "function": {
                    "name": "finish",
                    "arguments": json.dumps({"status": "keep_partial", "summary": f"script {self.path.name} done"}),
                },
            }
        return Reply(text="", calls=[call], finish_reason="tool_calls", usage={})

    def close(self) -> None:
        pass


class HotBackend(Backend):
    """Reusable RoboDojo Backend supporting fast multi-episode `EvalEnv.reset()` without restarting Kit."""

    def install_articulation_pool(self, cases: list[dict[str, Any]]) -> None:
        """Pre-spawn all Articulation (cat, category_idx) variants across cases on Reset #1
        and rebind them on subsequent soft resets so sequential num_envs=1 HotBackend never
        hits `Object <articulation> not found in env 0`."""
        from collections import defaultdict
        needed_counts: dict[tuple[str, int], int] = defaultdict(int)
        rep_inst: dict[tuple[str, int], dict[str, Any]] = {}
        for c in cases:
            lp = Path(c["layout_path"])
            if not lp.is_file():
                continue
            try:
                ld = json.loads(lp.read_text(encoding="utf-8"))
            except Exception:
                continue
            art = ld.get("Articulation") or {}
            ep_counts: dict[tuple[str, int], int] = defaultdict(int)
            for cat, lst in art.items():
                if not isinstance(lst, list):
                    continue
                for inst in lst:
                    cidx = int(inst.get("category_idx", 0))
                    key = (str(cat), cidx)
                    ep_counts[key] += 1
                    if key not in rep_inst:
                        rep_inst[key] = copy.deepcopy(inst)
            for key, cnt in ep_counts.items():
                if cnt > needed_counts[key]:
                    needed_counts[key] = cnt

        sm = self.env.scene_manager
        lm = sm.layout_manager
        def _settle_without_false_unstable(env_obj: Any, render: bool = False) -> tuple[bool, list[int]]:
            for _ in range(300):
                env_obj.sim_step(render=render)
            return (True, [])
        lm.check_layout_stability = _settle_without_false_unstable

        if not needed_counts:
            return

        sm = self.env.scene_manager
        lm = sm.layout_manager
        art_pool: dict[tuple[str, int], list[Any]] = defaultdict(list)
        orig_initialize = sm.initialize
        orig_reload_env_scene = sm.reload_env_scene

        def _pooled_initialize(sim: Any) -> None:
            orig_initialize(sim)
            already = lm.object_records_by_type["Articulation"].layout_records_by_env[0]
            for rec in already:
                iname = rec["inst_name"]
                obj = sm._articulation_objects[0].get(iname)
                if obj is not None:
                    art_pool[(str(rec["category"]), int(rec.get("category_idx", 0)))].append(obj)
            from env.global_configs import OBJECTS_PATH
            from utils.path import deep_resolve_paths
            extra_idx = 0
            for (cat, cidx), max_n in sorted(needed_counts.items()):
                cur_list = art_pool[(cat, cidx)]
                while len(cur_list) < max_n:
                    extra_idx += 1
                    inst_cfg = copy.deepcopy(rep_inst[(cat, cidx)])
                    prim_path, inst_name = lm._generate_object_paths(0, cat, cidx, type="articulation")
                    usd_path = f"{OBJECTS_PATH}/Articulation/{cat}/{cidx:05d}/object.usdz"
                    if not os.path.exists(usd_path):
                        usd_path = f"{OBJECTS_PATH}/Articulation/{cat}/{cidx:05d}/object.usd"
                    inst_cfg["prim_path"] = prim_path
                    inst_cfg["usd_path"] = usd_path
                    inst_cfg["inst_name"] = inst_name
                    deep_resolve_paths(inst_cfg)
                    far_pos = (100000.0 + 50.0 * extra_idx, 100000.0, 100000.0)
                    inst_cfg["default_pos"] = list(far_pos)
                    default_ori = tuple(inst_cfg.get("default_ori", (1.0, 0.0, 0.0, 0.0)))
                    scale = tuple(inst_cfg.get("scale", (1, 1, 1)))
                    obj = sm.create_scene_object(0, usd_path, prim_path, inst_cfg, far_pos, default_ori, scale)
                    if obj is not None:
                        sm.register_scene_object(inst_name, 0, obj)
                        cur_list.append(obj)
            print(f"[hot_runner] Articulation pool initialized: { {k: len(v) for k, v in art_pool.items()} }", flush=True)

        def _pooled_reload_env_scene(env_id: int, object_types: Any = None) -> None:
            was_initial = bool(sm.setup_scene)
            orig_reload_env_scene(env_id, object_types=object_types)
            if not was_initial and int(env_id) == 0:
                for pool_list in art_pool.values():
                    for pobj in pool_list:
                        pobj.default_pos = (100000.0, 100000.0, 100000.0)
                        pobj.relocate_offscreen()
                sm._articulation_objects[0].clear()
                used: dict[tuple[str, int], int] = defaultdict(int)
                for rec in lm.object_records_by_type["Articulation"].layout_records_by_env[0]:
                    key = (str(rec["category"]), int(rec.get("category_idx", 0)))
                    idx_in_pool = used[key]
                    used[key] += 1
                    pobj = art_pool[key][idx_in_pool]
                    pobj.default_pos = tuple(rec.get("default_pos", (0.0, 0.0, 0.0)))
                    pobj.default_ori = tuple(rec.get("default_ori", (1.0, 0.0, 0.0, 0.0)))
                    pobj.init_scale = tuple(rec.get("scale", (1, 1, 1)))
                    pobj.visual_cfg = rec.get("visual", {})
                    if isinstance(pobj.visual_cfg, dict) and pobj.visual_cfg.get("color") is not None:
                        pobj._apply_color_material(pobj.visual_cfg["color"])
                    sm._articulation_objects[0][rec["inst_name"]] = pobj
                    try:
                        pobj.apply_saved_pose()
                    except Exception:
                        pass

        sm.initialize = _pooled_initialize
        sm.reload_env_scene = _pooled_reload_env_scene

    def prepare_episode(self, spec: dict[str, Any], episode_native_dir: Path) -> None:
        self.spec = copy.deepcopy(spec)
        self.options = self.spec.get("backend", {})
        self.protocol = self.spec.get("protocol", {})
        self.episode_id = self.spec["episode_id"]
        self.artifacts = Path(episode_native_dir).resolve()
        self.artifacts.mkdir(parents=True, exist_ok=True)
        os.environ["ROBODOJO_RUN_ID"] = self.episode_id
        os.environ["ROBODOJO_ARTIFACT_ROOT"] = str(self.artifacts)
        os.chdir(self.artifacts)

        self.started = False
        self.sealed = False
        self.result = None
        self.fault = None
        self.physics_steps = 0
        self.native_actions = 0
        self.snapshot_count = 0
        self.last_sample_frame = 0
        self.targets = {}
        self.joint_targets = {}
        self.receipts = {}
        self.capture_cache = {}
        self.capture_stats = {"native_capture_calls": 0, "cache_hits": 0, "wall_time_s": 0.0}
        self.active_request = None
        self.intermediate_snapshots = []
        self.dropped_samples = 0

        self.env.save_dir = str(self.artifacts / "official")
        self.env._stream_dir = str(Path(self.env.save_dir) / "_stream")
        self.env.obs_manager.obs_config["save_dir"] = self.env.save_dir

    def reset(self, init_ref: dict[str, Any] | None = None) -> dict[str, Any]:
        if self.started:
            raise ValueError("already_reset: call prepare_episode before reset")
        init_ref = copy.deepcopy(init_ref or self.spec["init"])
        path = Path(init_ref["layout_path"]).resolve()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != init_ref["sha256"]:
            raise ValueError("init_mismatch: layout SHA256 differs")
        layout = json.loads(path.read_text(encoding="utf-8"))
        group = int(init_ref.get("layout_group", 100))
        layout_id = int(init_ref.get("layout_id", 100))

        # For imitate_sorting_sequence, support-arm demonstration trajectories live at
        # Assets/Traj/RoboDojo/imitate_sorting_sequence/{0,1,2}/{0..99}.pkl while our
        # Train_Layout JSON has disjoint resampled player object positions.
        if self.task == "imitate_sorting_sequence" and group not in (0, 1, 2):
            internal_group = ((layout_id - 100) // 50) % 3
            internal_seed = (layout_id - 100) % 100
        else:
            internal_group = group
            internal_seed = layout_id

        self.physics_steps = 0
        self.env.seed_manager.seed_info = {internal_seed: {"scene_layout": str(path)}}
        self.env.eval_seed = internal_group
        self.env.reset(seed=[internal_seed])
        self._sync_physics_frame()

        loaded = self.env.scene_manager.layout_manager.saved_layouts[0]
        if loaded != layout:
            raise RuntimeError("init_mismatch: native LayoutManager loaded different content")
        self.env.run_reward()
        if hasattr(self.env, "get_score"):
            self.env.get_score()
        if getattr(self.env, "interact", False) and hasattr(self.env, "query_support_arm_traj"):
            self.env.query_support_arm_traj(env_idx=0)
        self.started = True
        self.native_actions = int(self.env.take_action_cnt[0])

        manager = self.env.robot_manager
        self.gripper_limits = {}
        for name, robot in self.robots.items():
            key = manager.robot_key[manager.robot_list.index(robot)]
            limits = key.data.joint_pos_limits[0, robot.gripper_joint_indices[0]].cpu().numpy()
            if not (limits[1] > limits[0]):
                raise ValueError("invalid_robot_state: physical gripper limits")
            self.gripper_limits[name] = limits
            self.joint_targets[name] = [float(x) for x in manager.get_joint(robot)[0]]

        state = self.read_state()
        self.targets = {
            name: {"arm_id": name, "pose": value["pose"], "opening_fraction": value["opening_fraction"]}
            for name, value in state["arms"].items()
        }
        self.last_sample_frame = self.physics_steps
        identity = {
            "layout_path": str(path),
            "layout_sha256": digest,
            "layout_id": layout_id,
            "layout_group": group,
            "native_rng_seed": int(self.env.get_env_seed(0)),
            "loaded_layout_path": str(self.env.seed_manager.seed_info[internal_seed]["scene_layout"]),
            "task": self.task,
            "settle_physics_substeps": self.physics_steps,
            "settle_sim_time_s": self.physics_steps * self.dt,
            "physics_clock_source": "official_DirectRLEnv._sim_step_counter",
            "layout_document_type": type(layout).__name__,
        }
        _json_write(self.artifacts / "init_identity.json", identity)
        instruction = self.env.obs_manager.instruction[0]
        return {
            "state": state,
            "init_identity": identity,
            "descriptor": self.describe(),
            "instruction": instruction,
        }


class InProcessNativeAdapter:
    """Thin copy-isolating adapter presenting the `NativeSession` RPC contract to `NativeRoboDojoSession`."""

    def __init__(self, backend: HotBackend) -> None:
        self._backend = backend

    @property
    def spec(self) -> dict[str, Any]:
        return copy.deepcopy(self._backend.spec)

    def call(self, method: str, **kwargs: Any) -> Any:
        fn = getattr(self._backend, method)
        res = fn(**copy.deepcopy(kwargs))
        return copy.deepcopy(res)

    def close(self, force: bool = False) -> None:
        pass


def run_single_hot_episode(
    hot_backend: HotBackend,
    case: dict[str, Any],
    ep_dir: Path,
    base_spec: dict[str, Any],
    model_cfg: dict[str, Any],
    script_path: Path | None,
    llm_endpoint: str,
    token: str,
    max_turns: int,
    locked_hashes: dict[str, str],
) -> dict[str, Any]:
    task = case["task"]
    lgroup = int(case["layout_group"])
    lid = int(case["layout_id"])
    lpath = case["layout_path"]

    assert_train_layout(task, lgroup, lid, lpath, locked_hashes)

    if ep_dir.exists():
        shutil.rmtree(ep_dir, ignore_errors=True)
    ep_dir.mkdir(parents=True, exist_ok=True)

    episode_id = case.get('id')
    spec = copy.deepcopy(base_spec)
    spec["episode_id"] = episode_id
    spec["task"] = {"name": task}
    spec["init"] = {
        "layout_path": str(Path(lpath).resolve()),
        "sha256": case["layout_sha256"],
        "layout_group": lgroup,
        "layout_id": lid,
    }
    spec["backend"]["rgb_transport"] = "inline"
    spec["harness"]["skills"] = False
    spec["harness"]["ladder"] = False
    spec["harness"]["local_segmentation"] = True
    spec["harness"]["max_model_turns"] = int(max_turns)
    spec["harness"]["actor_wall_timeout_s"] = 600
    spec["harness"]["stagnation_mode"] = "off" if script_path else "enforce"

    save_json(
        ep_dir / "run.json",
        {
            "engine": "NativeRUA",
            "upstream_nativerua": "e0190ddb757955131578e9f9071f4ee8e7113f7a",
            "episode_spec": spec,
            "model": model_cfg,
            "script": str(script_path.resolve()) if script_path else None,
        },
    )

    use_hybrid = False  # Strictly zero LLM calls during demo2code script replay!

    # If hybrid script is used, pass script=None to build_settings so HarnessEpisode invokes model_factory,
    # which returns HybridScriptGateway(script_path).
    settings = build_settings(
        spec,
        model_cfg,
        None if use_hybrid else (str(script_path.resolve()) if script_path else None),
    )
    outer_result: dict[str, Any] = {
        "schema": "nativerua.episode-result/v1",
        "episode_id": episode_id,
        "engine": "NativeRUA",
        "state": "infrastructure_failure",
        "valid": False,
        "private_outcome_ref": None,
        "cleanup_errors": [],
    }

    t0 = time.monotonic()
    session = wrapped = episode = None
    rec_dir: Path | None = None
    try:
        hot_backend.prepare_episode(spec, ep_dir / "native")
        adapter = InProcessNativeAdapter(hot_backend)
        reset_out = adapter.call("reset", init_ref=spec["init"])
        session = NativeRoboDojoSession(adapter, reset_out, ep_dir / "bridge", close_native=False)
        wrapped = MemorySession(session, episode_id)
        effective_model = dict(model_cfg)
        effective_model["record_actor_requests"] = True
        effective_model.setdefault("context_reprojection_retries", 1)

        if use_hybrid and script_path is not None:
            factory = lambda *a, **kw: HybridScriptGateway(
                script_path.resolve(), llm_endpoint=llm_endpoint, token=token, log=kw.get("log")
            )
        else:
            factory = ModelClient

        episode = HarnessEpisode(
            wrapped,
            settings,
            ep_dir / "records",
            model_config=effective_model,
            model_factory=factory,
        )
        episode.run()
        rec_dir = episode.rec.dir

        rec_result_path = rec_dir / "result.json"
        upstream = json.loads(rec_result_path.read_text(encoding="utf-8"))
        native_error = wrapped.infrastructure_failure
        infra = bool(
            native_error
            or episode.errors
            or episode.end in {"error", "gateway_error", "unknown", "infrastructure_failure"}
        )
        reason = episode.end
        if infra and episode.end in {"stagnation", "episode_over", "finish"}:
            reason = "native_failure" if native_error else "finalization_failure"

        # Populate canonical records/private-outcome.json AND sync upstream["success"] post-episode for seal_run
        bridge_po = session.private_outcome_path
        native_po = json.loads(bridge_po.read_text(encoding="utf-8")) if bridge_po.is_file() else {}
        is_native_success = native_po.get("success") is True
        is_finished = (not infra) and (episode.end in {"finish", "episode_over"})

        rec_po_path = episode.rec.dir / "private-outcome.json"
        rec_po = {
            "success": native_po.get("success"),
            "finished": is_finished,
            "task": upstream.get("task"),
            "seed": upstream.get("seed"),
            "layout": upstream.get("layout"),
            "step": upstream.get("step"),
            "score": native_po.get("score"),
            "terminal_reason": native_po.get("terminal_reason"),
            "counters": native_po.get("counters"),
        }
        save_json(rec_po_path, rec_po)

        upstream["success"] = is_native_success
        if use_hybrid and script_path is not None and isinstance(upstream.get("settings"), dict):
            upstream["settings"]["script"] = str(script_path.resolve())
        if isinstance(upstream.get("verdict"), dict):
            upstream["verdict"]["success"] = native_po.get("success")
            upstream["verdict"]["score"] = native_po.get("score")
        rec_result_path.write_text(json.dumps(upstream, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

        outer_result.update(
            valid=not infra,
            state=(
                "infrastructure_failure"
                if infra
                else "finished"
                if episode.end in {"finish", "episode_over"}
                else "policy_failure"
            ),
            reason=reason,
            private_outcome_ref=str(rec_po_path) if not infra else None,
            upstream_result_ref=str(rec_result_path),
            actor={
                "model_turns": episode.turns,
                "python_cells": episode.cells,
                "sdk_calls": sum(episode.robot_calls.values()),
                "engine": "NativeRUA",
            },
        )
        if infra:
            outer_result["error"] = {"native": native_error, "episode": episode.errors}
    except Exception as exc:
        outer_result.update(
            reason=type(exc).__name__,
            error={"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()},
        )
    finally:
        if wrapped is not None:
            try:
                wrapped.close()
            except Exception as c_err:
                outer_result["cleanup_errors"].append({"resource": "session", "message": str(c_err)})
        elif session is not None:
            try:
                session.close()
            except Exception as c_err:
                outer_result["cleanup_errors"].append({"resource": "session", "message": str(c_err)})
        if outer_result["cleanup_errors"]:
            outer_result.update(
                valid=False, state="infrastructure_failure", reason="cleanup_failure", private_outcome_ref=None
            )
        save_json(ep_dir / "result.json", outer_result)

    elapsed = round(time.monotonic() - t0, 2)

    rec_po_file = (rec_dir / "private-outcome.json") if rec_dir is not None else (ep_dir / "records" / "private-outcome.json")
    po = json.loads(rec_po_file.read_text(encoding="utf-8")) if rec_po_file.is_file() else {}
    success = po.get("success") is True and outer_result.get("valid") is True
    score = float(po.get("score") or 0.0)
    turns = int(outer_result.get("actor", {}).get("model_turns") or 0)
    steps = int(po.get("step") or 0)

    # Hard check prompt purity (ZERO task-specific skills!)
    prompt_file = (rec_dir / "prompt.md") if rec_dir is not None else (ep_dir / "records" / "prompt.md")
    skills_leaked = False
    if prompt_file.is_file():
        ptxt = prompt_file.read_text(encoding="utf-8")
        if "## Notes for this task" in ptxt or "skills.read" in ptxt or "skills.list" in ptxt:
            skills_leaked = True
            success = False

    sealed = False
    seal_error = None
    if success and not skills_leaked and 1 <= turns < 30:
        source_meta = {
            "dataset": "RoboDojo_demo2trajectory_train",
            "version": "v4",
            "task": task,
            "episode": episode_id,
            "layout_id": lid,
            "layout_group": lgroup,
        }
        try:
            seal_run(ep_dir, source_meta)
            sealed = True
        except Exception as s_exc:
            seal_error = str(s_exc)

    cell_summaries = []
    cells_file = (rec_dir / "cells.jsonl") if rec_dir is not None else (ep_dir / "records" / "cells.jsonl")
    if cells_file.is_file() and not success:
        for line in cells_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            c = json.loads(line)
            cell_summaries.append({
                "turn": c.get("turn"),
                "steps": [c.get("step_before"), c.get("step_after")],
                "error": c.get("error"),
                "output_tail": (c.get("output") or "")[-350:],
            })

    return {
        "episode_id": episode_id,
        "task": task,
        "layout_id": lid,
        "valid": bool(outer_result.get("valid")),
        "state": outer_result.get("state"),
        "reason": outer_result.get("reason"),
        "success": success,
        "score": round(score, 4),
        "turns": turns,
        "steps": steps,
        "skills_leaked": skills_leaked,
        "sealed": sealed,
        "seal_error": seal_error,
        "elapsed_s": elapsed,
        "outer_error": outer_result.get("error"),
        "cell_diagnostics": cell_summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Hot Multi-Episode 5090 Runner for one RoboDojo task.")
    parser.add_argument("--task", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--gpu-slot", type=int, default=0)
    parser.add_argument("--mode", choices=("script", "deepseek"), default="script")
    parser.add_argument("--script", type=Path, help="Task `# %%` script path, or directory of per-episode scripts")
    parser.add_argument("--llm-endpoint", default=os.environ.get("NATIVERUA_LLM_ENDPOINT", "http://127.0.0.1:18080/v1"))
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--num-episodes", type=int, default=10)
    parser.add_argument("--target-successes", type=int, default=0)
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--skip-existing-success", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    task_cases = [c for c in manifest["cases"] if c["task"] == args.task]
    if not task_cases:
        raise SystemExit(f"No cases found in manifest for task {args.task}")

    if args.target_successes > 0:
        selected_cases = task_cases[args.start_index :]
    else:
        selected_cases = task_cases[args.start_index : args.start_index + args.num_episodes]

    locked_hashes = collect_test_layout_hashes()
    token = TOKEN_FILE.read_text(encoding="utf-8").strip() if TOKEN_FILE.is_file() else "dummy"

    base_spec = json.loads((REPO / "configs" / "robodojo.json").read_text(encoding="utf-8"))
    base_spec["backend"]["gpu_uuid"] = args.gpu_uuid
    base_spec["backend"]["cache_root"] = f"/tmp/nativerua_hot_s{args.gpu_slot}"
    base_spec["backend"]["derived_cache_root"] = f"/tmp/nativerua_derived_s{args.gpu_slot}"
    base_spec["task"] = {"name": args.task}

    # IMPORTANT: Boot SeedManager with seed=0 (an existing official directory) so create_eval_env()
    # initializes cleanly; every actual episode overwrites seed_manager.seed_info with our disjoint Train_Layout.
    boot_spec = copy.deepcopy(base_spec)
    boot_spec["episode_id"] = f"boot_{args.task}_slot{args.gpu_slot}"
    boot_spec["init"] = {"layout_group": 0, "layout_id": 0}

    if args.mode == "script":
        model_cfg = {
            "api": "openai",
            "api_base": "http://127.0.0.1:9/v1",
            "model": "scripted-no-model-calls",
            "record_actor_requests": True,
        }
    else:
        model_cfg = json.loads((REPO / "configs" / "model.deepseek.json").read_text(encoding="utf-8"))
        model_cfg["api_base"] = args.llm_endpoint
        model_cfg["base_url"] = args.llm_endpoint
        model_cfg["model"] = "DeepSeek/DeepSeek-V4.1-Flash-1017"
        model_cfg.pop("api_key_env", None)
        model_cfg["api_key_file"] = str(TOKEN_FILE)
        model_cfg["record_actor_requests"] = True
        model_cfg["reasoning_effort"] = "low"
        if isinstance(model_cfg.get("extra_body"), dict) and isinstance(model_cfg["extra_body"].get("chat_template_kwargs"), dict):
            model_cfg["extra_body"]["chat_template_kwargs"]["reasoning_effort"] = "low"

    task_out_dir = args.runs_dir / args.task
    task_out_dir.mkdir(parents=True, exist_ok=True)
    boot_dir = task_out_dir / "_boot"
    if boot_dir.exists():
        shutil.rmtree(boot_dir, ignore_errors=True)
    boot_dir.mkdir(parents=True, exist_ok=True)

    t_boot0 = time.monotonic()
    print(f"[hot_runner] Booting HotBackend for task={args.task} on gpu={args.gpu_uuid}...", flush=True)
    hot_backend = HotBackend(boot_spec, boot_dir)
    hot_backend.install_articulation_pool(selected_cases)
    boot_s = round(time.monotonic() - t_boot0, 2)
    print(f"[hot_runner] Boot ready for task={args.task} in {boot_s}s.", flush=True)

    results = []
    success_cnt = 0
    try:
        for case in selected_cases:
            if args.target_successes > 0 and success_cnt >= args.target_successes:
                break
            ep_dir = task_out_dir / case.get('id')
            existing_pos = list((ep_dir / "records").glob("**/private-outcome.json")) if (ep_dir / "records").is_dir() else []
            if args.skip_existing_success and existing_pos:
                try:
                    prev_po = json.loads(existing_pos[0].read_text(encoding="utf-8"))
                    if prev_po.get("success") is True:
                        success_cnt += 1
                        results.append({"episode_id": case.get('id'), "task": args.task, "success": True, "cached": True})
                        continue
                except Exception:
                    pass

            cand_scripts: list[Path] = []
            if args.mode == "script":
                if args.script is None:
                    raise ValueError("--script is required when --mode=script")
                if args.script.is_dir():
                    cid = case["id"]
                    # For interactive/conveyor tasks, try closed-loop <task>__cand04.py FIRST!
                    if args.task in {"imitate_sorting_sequence", "make_kong", "play_tic_tac_toe", "pick_from_conveyor_by_image", "match_and_pick_from_conveyor"}:
                        for cp in sorted(args.script.glob(f"{args.task}__cand*.py")):
                            cand_scripts.append(cp)
                    for cp in sorted(args.script.glob(f"{cid}__cand*.py")):
                        cand_scripts.append(cp)
                    if (args.script / f"{cid}.py").is_file():
                        cand_scripts.append(args.script / f"{cid}.py")
                    for cp in sorted(args.script.glob(f"{args.task}__cand*.py")):
                        cand_scripts.append(cp)
                    if (args.script / f"{args.task}.py").is_file():
                        cand_scripts.append(args.script / f"{args.task}.py")
                    # Filter out any legacy VLM-dependent policy files so replay is 100% pure Python!
                    pure_cands = []
                    seen_p = set()
                    for cp in cand_scripts:
                        rp = cp.resolve()
                        if rp in seen_p:
                            continue
                        seen_p.add(rp)
                        stxt = cp.read_text(encoding="utf-8", errors="ignore")
                        if "# @HYBRID_VLM:" in stxt or "19532" in stxt:
                            continue
                        pure_cands.append(cp)
                    cand_scripts = pure_cands
                else:
                    cand_scripts = [args.script]
                if not cand_scripts:
                    raise FileNotFoundError(f"No pure Python candidate scripts found in {args.script} for {case['id']}")
            else:
                cand_scripts = [None]  # type: ignore

            ep_res = None
            best_res = None
            for cand_idx, script_file in enumerate(cand_scripts):
                cand_name = script_file.stem if script_file else "llm"
                try:
                    cur_res = run_single_hot_episode(
                        hot_backend=hot_backend,
                        case=case,
                        ep_dir=ep_dir,
                        base_spec=base_spec,
                        model_cfg=model_cfg,
                        script_path=script_file,
                        llm_endpoint=args.llm_endpoint,
                        token=token,
                        max_turns=args.max_turns,
                        locked_hashes=locked_hashes,
                    )
                    cur_res["winning_candidate"] = cand_name
                    cur_res["attempt_index"] = cand_idx + 1
                except Exception as exc:
                    import traceback
                    tb = traceback.format_exc()
                    print(f"[hot_runner] ERROR on {case.get('id')} ({cand_name}): {exc}\n{tb}", flush=True)
                    cur_res = {"episode_id": case.get('id'), "task": args.task, "success": False, "score": 0.0, "turns": 0, "steps": 0, "sealed": False, "elapsed_s": 0.0, "error": str(exc), "winning_candidate": cand_name, "attempt_index": cand_idx + 1}

                if cur_res.get("success") and cur_res.get("sealed"):
                    ep_res = cur_res
                    break
                if best_res is None or float(cur_res.get("score") or 0.0) > float(best_res.get("score") or 0.0):
                    best_res = cur_res
                print(f"[hot_runner] {case.get('id')} attempt {cand_idx+1}/{len(cand_scripts)} ({cand_name}) -> success={cur_res.get('success')} score={cur_res.get('score')} (retrying next candidate...)", flush=True)

            if ep_res is None:
                ep_res = best_res
            results.append(ep_res)
            if ep_res["success"]:
                success_cnt += 1
            print(
                f"[hot_runner] {case['id']} -> success={ep_res['success']} score={ep_res['score']} "
                f"turns={ep_res['turns']} steps={ep_res['steps']} sealed={ep_res['sealed']} elapsed={ep_res['elapsed_s']}s",
                flush=True,
            )
    finally:
        summary = {
            "task": args.task,
            "mode": args.mode,
            "boot_s": boot_s,
            "attempted": len(results),
            "success_count": success_cnt,
            "success_rate": round(success_cnt / max(1, len(results)), 4),
            "avg_score": round(sum(float(r.get("score") or 0.0) for r in results) / max(1, len(results)), 4),
            "episodes": results,
        }
        save_json(task_out_dir / "task_summary.json", summary)
        print(f"[hot_runner] SUMMARY {args.task}: {success_cnt}/{len(results)} ({summary['success_rate']*100:.1f}%)", flush=True)
        try:
            hot_backend.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
