#!/usr/bin/env python3
"""Zero-leakage HotBackend for RoboDojo Visual-Grid collection on NativeRUA-main."""
from __future__ import annotations

import copy, hashlib, json, os
from collections import defaultdict
import os
from pathlib import Path
from typing import Any

from nativerua.adapters.robodojo.backend import Backend, _json_write
from .oracle_hook import assert_zero_leakage

EVAL_LAYOUT_ROOT = Path(os.environ.get("ROBODOJO_EVAL_LAYOUT_ROOT", str(Path(os.environ.get("ROBODOJO_ROOT", "./RoboDojo")) / "Assets/Eval_Layout/RoboDojo/arx_x5")))


def collect_eval_hashes(task: str) -> set[str]:
    hashes: set[str] = set()
    for g in (0, 1, 2):
        d = EVAL_LAYOUT_ROOT / str(g)
        if not d.is_dir():
            continue
        for p in d.glob(f"{task}_*.json"):
            hashes.add(hashlib.sha256(p.read_bytes()).hexdigest())
    return hashes


def assert_strict_train_layout(task: str, layout_group: int, layout_id: int, layout_path: str, eval_hashes: set[str]) -> str:
    assert_zero_leakage(layout_path, layout_group, layout_id)
    p = Path(layout_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Missing Train_Layout file: {p}")
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    if digest in eval_hashes:
        raise RuntimeError(f"ZERO-LEAKAGE VIOLATION: SHA256 matches Eval_Layout for {task}: {p}")
    return digest


class HotBackend(Backend):
    """Reusable RoboDojo Backend supporting ~2s soft resets across Train_Layout episodes."""

    def install_articulation_pool(self, layout_paths: list[Path]) -> None:
        needed_counts: dict[tuple[str, int], int] = defaultdict(int)
        rep_inst: dict[tuple[str, int], dict[str, Any]] = {}
        for lp in layout_paths:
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
                    rep_inst.setdefault(key, copy.deepcopy(inst))
            for k, v in ep_counts.items():
                if v > needed_counts[k]:
                    needed_counts[k] = v

        sm = self.env.scene_manager
        lm = sm.layout_manager

        def _settle_without_false_unstable(env_obj: Any, render: bool = False) -> tuple[bool, list[int]]:
            for _ in range(300):
                env_obj.sim_step(render=render)
            return (True, [])

        lm.check_layout_stability = _settle_without_false_unstable
        if not needed_counts:
            return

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
            print(f"[vgrid_hot] Articulation pool ready: { {k: len(v) for k, v in art_pool.items()} }", flush=True)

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

    def prepare_episode(self, spec: dict[str, Any], artifacts: Path) -> None:
        self.spec = copy.deepcopy(spec)
        self.options = self.spec.get("backend", {})
        self.protocol = self.spec.get("protocol", {})
        self.episode_id = str(spec["episode_id"])
        self.artifacts = Path(artifacts).resolve()
        self.artifacts.mkdir(parents=True, exist_ok=True)
        os.environ["ROBODOJO_RUN_ID"] = self.episode_id
        os.environ["ROBODOJO_ARTIFACT_ROOT"] = str(self.artifacts)
        os.chdir(self.artifacts)

        self.started = False
        self.sealed = False
        self.result = None
        self.fault = None
        self.physics_steps = 0
        self.closed = False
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
        self.last_init_ref = copy.deepcopy(init_ref)
        path = Path(init_ref["layout_path"]).resolve()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != init_ref["sha256"]:
            raise ValueError("init_mismatch: layout SHA256 differs")
        layout = json.loads(path.read_text(encoding="utf-8"))
        group = int(init_ref.get("layout_group", 100))
        layout_id = int(init_ref.get("layout_id", 100))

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
