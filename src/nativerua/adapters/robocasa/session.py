# Incorporated from NativeRUA e0190ddb, Apache-2.0; source: nativerua/benches/robocasa/session.py.
# Algorithm lineage and integration changes: docs/source-manifest.json.
"""A RoboCasa episode: the simulator server, the robot calls, the task card and the verdict."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any
import uuid

import numpy as np

from nativerua.adapters._common.pose import shown_angles
from nativerua.adapters._common.session import ArmSession
from nativerua.adapters.robocasa import protocol as P
from nativerua.adapters.robocasa.host import FINGER_STROKE_M
from nativerua.adapters.robocasa.host import CasaHost

from nativerua.resources import RESOURCE_ROOT
ROOT = RESOURCE_ROOT
CAMERA_WORDS = {"left": "high up behind the base on its left, looking ahead and down",
                "right": "high up behind the base on its right, looking ahead and down",
                "wrist": "on the hand, looking where the fingers point"}


class CasaSession(ArmSession):
    bench = "robocasa"
    proxy = "nativerua.adapters.robocasa.proxy"
    server_module = "nativerua.adapters.robocasa.server"
    host_class = CasaHost

    def __init__(self, info: dict[str, Any], *, python: str, env_file: str | None = None,
                 egl_device: str | None = None, size: int = P.IMAGE_SIZE):
        super().__init__(info, python=python, env_file=env_file, egl_device=egl_device, size=size)
        self.task = str(info["task_name"])
        self.seed = int(info["eval_seed"])
        self.split = P.split_of(info.get("split"))
        P.task_set(self.task)
        self.episode_id = str(info.get("episode_id") or f"robocasa-{self.task}-{self.seed}")
        self.private_outcome_path = None
        self._public_events = []
        self._snapshots = {}

    @property
    def infrastructure_failure(self):
        return {"code": "native_failure", "message": self.failure} if self.failure else None

    def public_state(self):
        """Only acknowledged robot proprioception; never environment object state or grading."""
        if self.host is None:
            return None
        from scipy.spatial.transform import Rotation

        p = self.host.proprio
        tcp = np.asarray(p["tcp"], float)
        quaternion = Rotation.from_matrix(tcp[:3, :3]).as_quat()[[3, 0, 1, 2]]
        return {"episode_id": self.episode_id, "state_version": int(self.step),
                "physics_frame": int(self.step), "sim_time_s": self.step * P.STEP_S,
                "pose_frame": "RoboCasa_episode_start", "coordinate_frame": "RoboCasa_episode_start",
                "arms": {"hand": {"pose": {"position_m": tcp[:3, 3].tolist(),
                                           "quaternion_wxyz": quaternion.tolist()},
                                   "joint_positions_rad": np.asarray(p["joints"]).tolist(),
                                   "gripper_width_m": float(p["width"]),
                                   "pose_reference": "grasp_point", "pose_source": "robot_forward_kinematics"}},
                "base": {"x_m": float(p["base"][0]), "y_m": float(p["base"][1]),
                         "heading_rad": float(p["base"][2]), "torso_m": float(p["torso"])}}

    def public_snapshot(self):
        """Archive already observed RGB/RGB-D and calibration, without forcing another observation."""
        if self.host is None or self.host._views is None or self.host._views[0] != self.step:
            return None
        step = int(self.step)
        if step not in self._snapshots:
            from PIL import Image

            folder = Path(self.rec.dir) / "public-observations" / f"step-{step}"
            folder.mkdir(parents=True, exist_ok=True)
            frames = {}
            for cam, view in self.host._views[1].items():
                rgb, depth = folder / f"{cam}.png", folder / f"{cam}.npy"
                Image.fromarray(view.image).save(rgb)
                np.save(depth, view.depth, allow_pickle=False)
                c = view.camera
                frames[cam] = {"rgb_path": str(rgb), "depth_path": str(depth), "depth_unit": "m",
                               "width": c.width, "height": c.height, "focal_px": c.focal,
                               "camera_to_episode": c.pose.tolist(),
                               "camera_axes": "MuJoCo: -Z forward, +Y up; pixels top-left"}
            self._snapshots[step] = {"episode_id": self.episode_id, "snapshot_id": f"{self.episode_id}-step-{step}",
                                     "state_version": step, "physics_frame": step, "sim_time_s": step * P.STEP_S,
                                     "frames": frames}
        return copy.deepcopy(self._snapshots[step])

    def public_sdk_descriptor(self):
        frame = "RoboCasa_episode_start"
        move = {"frame_id": frame, "tcp_frame": "grasp_point", "pose_reference": "grasp_point",
                "position_unit": "m", "angle_unit": "degree",
                "orientation_convention": "robot.goto pitch/yaw/roll; +X approach, +Y closing",
                "target_types": ["Thing", "Spot", "SingleArmMove", "SingleArmStatus"]}
        perception = {name: {} for name in ("image", "look", "camera")}
        if self.depth:
            perception["depth"] = {}
        perception.update({name: {"frame_id": frame, "position_unit": "m", "frame_argument": "implicit"}
                           for name in ("to_world", "to_pixel")})
        if self.perception:
            perception.update(find={}, measure={})
        return {"episode_id": self.episode_id, "frame_id": frame,
                "arms": {"hand": {"arm_argument": "implicit", "move_to": move,
                                   "gripper": {"opening_unit": "fraction_0_closed_1_open"}}},
                "perception": perception}

    def dispatch(self, name, args, kwargs):
        before = self.step
        before_state = self.public_state()
        old_snapshot = self.public_snapshot()
        returned = False
        try:
            result = super().dispatch(name, args, kwargs)
            returned = True
            return result
        finally:
            if not self.failure and self.host is not None:
                if self.step != before:
                    state = self.public_state()
                    self._public_events.extend([
                        ("action", {"request_id": uuid.uuid4().hex, "method": name,
                                    "arguments": {"args": repr(args)[:2000], "kwargs": repr(kwargs)[:2000]},
                                    "receipt": {"before": before_state, "after": state,
                                                "execution_state": "returned" if returned else "interrupted",
                                                "actual_duration_s": (self.step - before) * P.STEP_S}}),
                        ("state", state),
                    ])
                snapshot = self.public_snapshot()
                if snapshot and (old_snapshot is None or snapshot["snapshot_id"] != old_snapshot["snapshot_id"]):
                    self._public_events.append(("observation", snapshot))

    def drain_public_events(self):
        events, self._public_events = self._public_events, []
        return events

    def conclude(self, timeout_s):
        verdict = super().conclude(timeout_s)
        if verdict is not None and not self.failure:
            target = Path(self.rec.dir) / "private-outcome.json"
            target.write_text(json.dumps({"benchmark": self.bench, "task": self.task, "seed": self.seed,
                                          "split": self.split, **verdict}, indent=2, allow_nan=False) + "\n")
            self.private_outcome_path = str(target)
        return verdict

    def conclude_ungraded(self, timeout_s):
        self.finished = True
        return {"success": None, "ungraded": True, "step": self.step, "step_limit": self.step_limit}

    def open_args(self) -> dict[str, Any]:
        return {"task": self.task, "seed": self.seed, "split": self.split}

    # -- names -----------------------------------------------------------------------------------
    def record_name(self) -> str | None:
        return f"{self.task}_s{self.seed}"

    def prompt_variant(self) -> str | None:
        return None if self.depth else "rgb"

    def labels(self) -> dict[str, Any]:
        return {"task": self.task, "seed": self.seed, "layout": self.facts.get("layout_id")}

    def card(self, settings) -> tuple[str, dict]:
        f, host = self.facts, self.host
        horizon = int(f.get("horizon") or P.HORIZON[self.task])
        tcp = host.start_tcp
        p, y, r = (round(v) + 0 for v in shown_angles(tcp[:3, :3]))  # + 0: no "-0"
        xyz = ", ".join(f"{v:.3f}" for v in tcp[:3, 3])
        opening = max(0.0, min(1.0, float(host.proprio["width"]) / FINGER_STROKE_M))
        lines = ["# Task card", "",
                 f"Instruction (from the benchmark; it is authoritative): {f.get('instruction')!r}",
                 f"Task: {self.task} (RoboCasa)",
                 f"Step budget: {horizon} steps ({horizon * P.STEP_S:.0f} s of simulated time) for the whole episode "
                 f"(used so far: {self.step or 0}). The episode ends by itself the moment the task is done.",
                 f"Start pose of the hand (robot.home() returns to it): grasp point ({xyz}), pitch {p} yaw {y} "
                 f"roll {r}, gripper opening {opening:.2f}.",
                 "The base starts at (0, 0) heading 0: the start frame has its origin on the floor under the base, "
                 "x forward, y to the left, z up."]
        shown = [c for c in self.cams if c in self.first]
        words = "; ".join(f"{c} ({CAMERA_WORDS[c]})" for c in shown)
        lines.append(f"Pictures 1-{len(shown)} below: {words}, at the start; they stay in the conversation.")
        used = {"task": self.task, "skill": False, "depth": bool(getattr(self, "depth", False))}
        return "\n".join(lines) + "\n", used

    def result_fields(self, verdict: dict) -> dict[str, Any]:
        f = self.facts
        seed_set = P.seed_set(self.seed) if self.split == "pretrain50" else None
        return {"task": self.task, "seed": self.seed, "split": self.split, "task_set": P.task_set(self.task),
                "seed_set": seed_set, "layout_id": f.get("layout_id"), "style_id": f.get("style_id"),
                "instruction": self.instruction}

    # -- records ---------------------------------------------------------------------------------
    def row_extra(self, rest: np.ndarray) -> dict[str, Any]:
        return {"base": [round(float(rest[0]), 5), round(float(rest[1]), 5), round(math.degrees(float(rest[2])), 3)]}


def create_session(spec: dict[str, Any], artifacts: Path) -> CasaSession:
    """Registry entry for nativerua.harness.run."""
    backend = spec.get("backend", {}) or {}
    task_cfg = spec.get("task", {}) or {}
    init_cfg = spec.get("init", {}) or {}
    has_depth = backend.get("depth", (spec.get("harness") or {}).get("depth", False))
    info = {
        "episode_id": spec.get("episode_id"),
        "task_name": task_cfg.get("name") or task_cfg.get("task_name") or spec.get("task_name"),
        "eval_seed": init_cfg.get("seed", init_cfg.get("eval_seed", spec.get("eval_seed", 0))),
        "split": task_cfg.get("split", init_cfg.get("split")),
        "depth": bool(has_depth),
    }
    session = CasaSession(
        info,
        python=str(backend.get("python", "python3")),
        env_file=backend.get("env_file"),
        egl_device=backend.get("egl_device"),
    )
    session.sim_socket = backend.get("sim_socket")
    return session
