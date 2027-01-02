"""Official RoboDojo session with public robot data and post-episode grading.

Motion, perception and task-card mechanisms incorporate NativeRUA e0190ddb
(Apache-2.0); native-process binding and evidence projection are NativeRUA additions.
The official synchronous path owns one Session, without the legacy XPL Session
inheritance layer. Native task judgement is read only by conclude().
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import os
from pathlib import Path
import uuid

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from nativerua.adapters._common.process import NativeSession

from nativerua.robot.geometry import pose_from_xyzwxyz
from nativerua.robot.errors import Refused
from nativerua.core.runtime.kernel import Stop
from nativerua.robot.control.chain import arm_chain
from nativerua.robot.control.chain import slide
from nativerua.adapters.robodojo.clean.driver import EpisodeOver
from nativerua.adapters.robodojo.clean.ik import speed_named
from nativerua.adapters.robodojo.clean.host import RobotHost
from nativerua.adapters.robodojo.clean.state import parse_obs
from nativerua.adapters.robodojo.clean.scene import Scene
from nativerua.adapters.robodojo.clean.scene import View
from nativerua.adapters.robodojo.xpl.session import _ROBODOJO_NUDGE, _ROBODOJO_TOOLS
from nativerua.robot.control.rig import ROBODOJO
from nativerua.robot.perception.cameras import Camera
from nativerua.robot.perception.cameras import cameras_for
from nativerua.robot.perception.cameras import check_cam
from nativerua.robot.perception.robotmask import robot_mask
from nativerua.robot.perception.spots import ON_ROBOT_PATCH
from nativerua.robot.perception.spots import from_pair
from nativerua.robot.perception.spots import on_plane
from nativerua.robot.perception.spots import picked_from
from nativerua.robot.perception.spots import pixel_of
from nativerua.adapters.session import Session
from nativerua.harness import prompts as cards


CAMERAS = {"head": "cam_head", "left_wrist": "cam_left_wrist", "right_wrist": "cam_right_wrist"}
ARMS = {"left", "right"}


def _append(path, value):
    strict = os.environ.get("NATIVERUA_STRICT_FSYNC") == "1"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()
        if strict:
            os.fsync(handle.fileno())
    if strict:
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n"); handle.flush(); os.fsync(handle.fileno())


def snapshot_cameras(snapshot):
    """Return URDF pinhole camera models (or archived native calibration when explicitly present)."""
    info = getattr(snapshot, "info", None)
    frames = info.get("native_camera_calibration", {}) if isinstance(info, dict) else {}
    if not frames:
        return cameras_for(snapshot)
    cameras = {}
    for name in snapshot.images:
        frame = frames.get(name, {})
        intrinsic = np.asarray(frame.get("K"), dtype=float)
        transform = np.asarray(frame.get("T_episode_camera"), dtype=float)
        if (intrinsic.shape != (3, 3) or transform.shape != (4, 4)
                or not np.isfinite(intrinsic).all() or not np.isfinite(transform).all()
                or intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0
                or not np.allclose(intrinsic[2], [0, 0, 1])
                or not np.allclose(transform[3], [0, 0, 0, 1])
                or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5)
                or abs(np.linalg.det(transform[:3, :3]) - 1) > 1e-5):
            raise ValueError(f"Native RGB camera {name} has no valid matched optical calibration")
        height, width = snapshot.images[name].shape[:2]
        if (frame.get("width"), frame.get("height")) != (width, height):
            raise ValueError("Native camera calibration has a different image grid")
        cameras[name] = Camera.from_cv(name, intrinsic, transform, width, height)
    return cameras


def check_initial_fk(first):
    """Validate the upstream motion rig against allowed measured joints/link6 poses."""
    report = {}
    for arm in sorted(ARMS):
        expected = arm_chain(arm).flange(first.arms[arm].joints)
        measured = first.arms[arm].flange
        position = float(np.linalg.norm(expected[:3, 3] - measured[:3, 3]))
        angle = float(Rotation.from_matrix(expected[:3, :3].T @ measured[:3, :3]).magnitude())
        report[arm] = {"position_error_m": position, "rotation_error_rad": angle,
                       "passed": position <= .001 and angle <= .01}
    return {"passed": all(row["passed"] for row in report.values()), "arms": report,
            "scope": "Public measured joint/link6 pose compared with pinned NativeRUA URDF rig"}


class NativeCameraScene(Scene):
    def _pictures(self, snapshot):
        cameras = snapshot_cameras(snapshot)
        openings = self._openings(snapshot)
        return {name: View(name, snapshot.seq, camera, snapshot.images[name], snapshot.arms_in_pictures, openings)
                for name, camera in cameras.items()}


class NativeCameraHost(RobotHost):
    def cameras_now(self, cams=None):
        cameras = snapshot_cameras(self.snap)
        return cameras if cams is None else {name: cameras[name] for name in cams}

    def _to_world(self, cam, xy, *, z=None, pair=None):
        # Pixel choices refer to the last displayed picture of each camera. Preserve
        # that picture's extrinsics if an arm has moved since it was displayed.
        cam = check_cam(cam)
        if isinstance(xy, np.ndarray) and xy.ndim == 2 and xy.shape[1] == 2:
            return [self._to_world(cam, row, z=z, pair=pair) for row in xy]
        if isinstance(xy, (list, tuple)) and len(xy) > 0 and isinstance(xy[0], (list, tuple, np.ndarray)):
            arr = np.asarray(xy, dtype=float)
            if arr.ndim == 2 and arr.shape[1] == 2:
                return [self._to_world(cam, row, z=z, pair=pair) for row in xy]
        snapshots = {name: picked_from(self, name) for name in self.snap.images}
        cameras = {name: snapshot_cameras(snapshot)[name] for name, snapshot in snapshots.items()}
        xy = pixel_of(xy, cameras[cam])
        picks = [(cam, xy)]
        if z is not None and pair is not None:
            raise Refused("give z= or pair=, not both")
        if z is not None:
            try:
                z = float(z)
            except (TypeError, ValueError):
                raise Refused("z must be a finite height in world metres") from None
            if not np.isfinite(z):
                raise Refused("z must be a finite height in world metres")
            spot = on_plane(cameras[cam], xy, z, f"plane z = {z:.3f}")
        elif pair is not None:
            spot = from_pair(cameras, cam, xy, pair)
            other = check_cam(pair[0])
            picks.append((other, pixel_of(pair[1], cameras[other])))
        elif self.scene is not None:
            current_snap = self.snap
            try:
                self.snap = snapshots[cam]
                spot = self.scene.surface_spot(cam, xy)
            finally:
                self.snap = current_snap
        else:
            spot = on_plane(cameras[cam], xy, self.rig.table_z, "the table plane (no object measurement)")
            spot.warning = "Assumes this pixel shows the table; provide z= or pair= for an observed object feature"
        warnings = []
        for name, pixel in picks:
            snapshot = snapshots[name]
            mask = robot_mask(cameras[name], snapshot.arms_in_pictures, margin_px=0)
            x, y = (int(round(value)) for value in pixel)
            x, y = np.clip(x, 0, mask.shape[1] - 1), np.clip(y, 0, mask.shape[0] - 1)
            patch = mask[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
            if mask[y, x] or float(patch.mean()) > ON_ROBOT_PATCH:
                warnings.append(f"The selected {name} pixel is on the robot in its displayed image")
            if snapshot.seq != self.snap.seq:
                warnings.append(f"The {name} pixel is from a historical displayed image; the inferred surface may have moved")
        if warnings:
            spot.warning = "; ".join(([spot.warning] if spot.warning else []) + warnings)
        return spot


class NativeDojoBridge:
    """Synchronous Bridge.act: exactly one acknowledged official joint action."""

    def __init__(self, native, reset, artifacts, info):
        self.native = native
        self.artifacts = Path(artifacts).resolve()
        self.artifacts.mkdir(parents=True, exist_ok=False)
        self.info = dict(info)
        self.instruction = str(reset.get("instruction") or reset["descriptor"].get("instruction") or "")
        if not self.instruction:
            raise ValueError("Native RoboDojo reset has no public instruction")
        raw_detailed = reset.get("detailed_instruction") or reset["descriptor"].get("detailed_instruction")
        self.detailed_instruction = (
            str(raw_detailed).strip() if isinstance(raw_detailed, str) and raw_detailed.strip() else None
        )
        descriptor = reset["descriptor"]
        policy = {arm["arm_id"] for arm in descriptor["arms"] if arm["ownership"] == "policy"}
        if policy != ARMS:
            raise ValueError("NativeRUA's Dojo rig requires left and right policy arms; environment-owned arms cannot be controlled")
        self.step_limit = int(descriptor["native_action_budget"])
        transform = np.asarray(descriptor["binding"]["T_native_tcp"], dtype=float)
        if (transform.shape != (4, 4) or not np.isfinite(transform).all()
                or not np.allclose(transform[3], [0, 0, 0, 1])
                or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-6)
                or abs(np.linalg.det(transform[:3, :3]) - 1) > 1e-6):
            raise ValueError("Native TCP calibration is not a rigid transform")
        self.tcp_to_flange = np.linalg.inv(transform)
        self.state = copy.deepcopy(reset["state"])
        self.snapshot = None
        self.observation = None
        self.seq = 0
        self.fault = None
        self.finished = False
        self._defer_capture = 0
        self._capture_dirty = False
        self.public_events = [("state", copy.deepcopy(self.state))]
        self._refresh()

    @property
    def over(self):
        return bool(self.finished or self.fault or self.state.get("terminal"))

    @property
    def verdict(self):
        # Only public protocol facts. Never put a native grade in this property:
        # NativeRUA's RobotHost may use it in a model-visible Stop message.
        if not self.over:
            return None
        return {"step": self.state["counters"]["native_actions"], "step_limit": self.step_limit}

    def begin_deferred_capture(self):
        self._defer_capture += 1

    def end_deferred_capture(self):
        self._defer_capture = max(0, self._defer_capture - 1)
        if self._defer_capture == 0 and self._capture_dirty and not self.fault:
            self._capture_dirty = False
            self._refresh(bump_seq=False)
            return self.seq, self.observation
        return self.seq, None

    def flush_capture(self):
        if self._capture_dirty and not self.fault:
            self._capture_dirty = False
            self._refresh(bump_seq=False)

    def latest(self):
        self.flush_capture()
        return self.seq, self.observation

    def _fail(self, error):
        if self.fault is None:
            self.fault = {"code": str(getattr(error, "code", type(error).__name__)), "message": str(error)}
            _append(self.artifacts / "bridge-errors.jsonl", {"state_version": self.state.get("state_version"), **self.fault})

    def _raw_state(self):
        raw = {}
        for arm in sorted(ARMS):
            value = self.state["arms"][arm]
            applied = value.get("applied_opening_fraction")
            if (value.get("applied_opening_source") != "native_prev_control" or type(applied) not in (int, float)
                    or not np.isfinite(applied) or not 0 <= applied <= 1):
                raise ValueError("RoboDojo must expose the native applied gripper command; requested/measured opening is not interchangeable")
            pose = value["pose"]
            values = np.asarray([*pose["position_m"], *pose["quaternion_wxyz"]], dtype=float)
            if values.shape != (7,) or not np.isfinite(values).all() or abs(np.linalg.norm(values[3:]) - 1) > 1e-4:
                raise ValueError("Native canonical pose must have finite position and unit wxyz quaternion")
            matrix = pose_from_xyzwxyz([*pose["position_m"], *pose["quaternion_wxyz"]]) @ self.tcp_to_flange
            quat = Rotation.from_matrix(matrix[:3, :3]).as_quat()[[3, 0, 1, 2]]
            raw[f"{arm}_ee_pose"] = [*matrix[:3, 3].tolist(), *quat.tolist()]
            joints = np.asarray(value["joints"], dtype=float)
            if joints.shape != (6,) or not np.isfinite(joints).all():
                raise ValueError("Native Dojo arm must have six finite measured joints")
            raw[f"{arm}_arm_joint_state"] = joints.tolist()
            raw[f"{arm}_ee_joint_state"] = [float(applied)]
        return raw

    def _refresh_state_only(self):
        raw_state = self._raw_state()
        prev_vision = self.observation["vision"] if self.observation else {}
        prev_cal = (
            ((self.observation or {}).get("additional_info") or {})
            .get("nativerua", {})
            .get("native_camera_calibration", {})
        )
        status = {**self.info, "step": self.state["counters"]["native_actions"],
                  "step_limit": self.step_limit, "pictures_behind": 1,
                  "native_camera_calibration": prev_cal}
        detailed = getattr(self, "detailed_instruction", None)
        extra_info = {"detailed_instruction": detailed} if detailed else {}
        self.observation = {"state": raw_state, "vision": prev_vision, "instruction": self.instruction,
                            "extra_info": extra_info,
                            "additional_info": {"frequency": 25., "nativerua": status}}
        self.seq += 1
        self._capture_dirty = True

    def _refresh(self, *, bump_seq=True):
        try:
            raw_state = self._raw_state()
            # NativeSession.call owns a freshly decoded JSON result. Public
            # snapshots/events and native artifact files remain independent.
            snapshot = self.native.call("capture", camera_ids=list(CAMERAS))
            if snapshot.get("state_version") != self.state["state_version"]:
                raise RuntimeError("Native capture and acknowledged joint state have different versions")
            physics = self.state.get("counters", {}).get("physics_substeps")
            if physics is not None and snapshot.get("physics_frame") != physics:
                raise RuntimeError("Native capture and acknowledged joint state have different physics frames")
            vision = {}
            fresh = True
            for name, native_name in CAMERAS.items():
                frame = snapshot["frames"][name]
                inline_b64 = frame.pop("rgb_inline_b64", None)
                if inline_b64 is not None:
                    import base64
                    data = base64.b64decode(inline_b64)
                else:
                    path = Path(frame["rgb_path"])
                    data = path.read_bytes()
                digest = hashlib.sha256(data).hexdigest()
                if frame.get("rgb_sha256") not in (None, digest):
                    raise ValueError("Native RGB artifact no longer matches its recorded hash")
                frame["rgb_sha256"] = digest
                with Image.open(io.BytesIO(data)) as image:
                    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
                if rgb.shape != (frame["height"], frame["width"], 3):
                    raise ValueError("Native RGB image dimensions differ from its snapshot metadata")
                vision[native_name] = {"color": rgb}
                fresh = fresh and frame.get("calibration_source") == "render_CameraParams"
            status = {**self.info, "step": self.state["counters"]["native_actions"],
                      "step_limit": self.step_limit, "pictures_behind": 0 if fresh else 1,
                      "native_camera_calibration": {name: {key: frame.get(key) for key in
                          ("K", "T_episode_camera", "width", "height")}
                          for name, frame in snapshot["frames"].items()}}
            detailed = getattr(self, "detailed_instruction", None)
            extra_info = {"detailed_instruction": detailed} if detailed else {}
            observation = {"state": raw_state, "vision": vision, "instruction": self.instruction,
                           "extra_info": extra_info,
                           "additional_info": {"frequency": 25., "nativerua": status}}
            _append(self.artifacts / "observations.jsonl", snapshot)
            self.snapshot = snapshot
            self.observation = observation
            if bump_seq:
                self.seq += 1
            self.public_events.append(("observation", copy.deepcopy(snapshot)))
        except Exception as error:
            self._fail(error)
            raise

    def act(self, action):
        if self.over:
            raise EpisodeOver(self.verdict)
        if not isinstance(action, dict) or not action:
            raise ValueError("An official joint action must be a nonempty dictionary")
        allowed = {f"{arm}_{part}_joint_state": size for arm in ARMS for part, size in (("arm", 6), ("ee", 1))}
        if not set(action) <= set(allowed):
            raise ValueError("Only this episode's policy arm and gripper joint keys may be controlled")
        checked = {}
        for key, values in action.items():
            row = np.asarray(values)
            if row.shape != (allowed[key],) or row.dtype.kind not in "iuf" or not np.isfinite(row).all():
                raise ValueError("Joint action must have the declared finite numeric shape")
            if key.endswith("_ee_joint_state") and not 0 <= row[0] <= 1:
                raise ValueError("Gripper action must be in [0, 1]")
            checked[key] = row.astype(float).tolist()
        request_id = "hexa-" + uuid.uuid4().hex
        version = self.state["state_version"]
        intent = {"request_id": request_id, "expected_version": version, "action": checked}
        try:
            _append(self.artifacts / "actions.jsonl", {"kind": "intent", **intent})
            receipt = self.native.call("native_joint_step", action=checked, request_id=request_id, expected_version=version)
            if (receipt.get("request_id") != request_id or receipt.get("native_actions") != 1
                    or receipt.get("before", {}).get("state_version") != version
                    or receipt.get("after", {}).get("state_version") != version + 1):
                raise RuntimeError("Native joint acknowledgement has inconsistent request/counter identity")
            self.state = copy.deepcopy(receipt["after"])
            _append(self.artifacts / "actions.jsonl", {"kind": "ack", **intent, "receipt": receipt})
            self.public_events.append(("action", {"method": "native_joint_step", "request_id": request_id,
                "arguments": {"action": checked}, "receipt": copy.deepcopy(receipt)}))
            if self._defer_capture > 0 and not self.over:
                self._refresh_state_only()
            else:
                self._capture_dirty = False
                self._refresh()
        except Exception as error:
            self._fail(error)
            raise
        return self.seq, self.observation


class NativeRoboDojoSession(Session):
    """One official native session; grade only after the common actor ends."""
    bench = "robodojo"
    proxy = "nativerua.adapters.robodojo.clean.proxy"

    def __init__(self, native, reset, artifacts, info=None, close_native=True):
        identity = reset.get("init_identity", {})
        spec = getattr(native, "spec", {})
        labels = {"task_name": identity.get("task") or spec.get("task", {}).get("name"),
                  "eval_seed": identity.get("native_rng_seed"), "layout": identity.get("layout_id")}
        labels.update(info or {})
        bridge = NativeDojoBridge(native, reset, artifacts, labels)
        super().__init__(labels)
        self.bridge = bridge
        self.host = self.first = self.rec = None
        self.native = native
        self.native_outcome = None
        self.private_outcome_path = bridge.artifacts / "private-outcome" / "result.json"
        self.close_native = close_native
        self._native_closed = False
        self._scene_closed = False

    @property
    def infrastructure_failure(self):
        return copy.deepcopy(self.bridge.fault)

    def open(self, settings, rec, attach):
        self.rec = rec
        try:
            seq, raw = self.bridge.latest()
            first = parse_obs(raw, seq)
            snapshot_cameras(first)  # Preflight every actual camera before model/control calls.
            report = check_initial_fk(first)
            _save(self.bridge.artifacts / "initial-fk.json", report)
            if not report["passed"]:
                raise ValueError("NativeRUA motion rig disagrees with measured native flange FK (limit 1 mm / 0.01 rad)")
            self._log_state(seq, raw, None)
            scene = NativeCameraScene(log=rec.event)
            self.host = NativeCameraHost(self.bridge, first, scene=scene, log=rec.event, attach=attach,
                                        on_step=self._log_state, speed=speed_named(settings.motion))
            self.first = first
            self.perception = scene is not None
        except Exception as error:
            self.bridge._fail(error)
            raise

    def dispatch(self, name, args, kwargs):
        try:
            return self.host.dispatch(name, args, kwargs)
        except Exception:
            if self.bridge.fault:
                raise Stop("Native simulator infrastructure failed; no action will be retried") from None
            raise

    @property
    def over(self):
        return self.bridge.over

    @property
    def verdict(self):
        return self.bridge.verdict

    def start_pictures(self):
        return [(cam, self.first.images[cam]) for cam in CAMERAS if cam in self.first.images]

    @property
    def step(self):
        return self.host.snap.step

    @property
    def step_limit(self):
        # Hide episode step budget from the model to comply with RoboDojo Agent Track §6.
        return None

    @property
    def instruction(self):
        return self.host.snap.instruction if self.host else None

    def frames(self):
        return self.host.snap.images

    def result_fields(self, verdict):
        return {"task": self.info.get("task_name"), "seed": self.info.get("eval_seed"),
                "layout": self.info.get("layout"), "instruction": self.instruction}

    def _log_state(self, seq, obs, action):
        state = obs.get("state") or {}
        info = ((obs.get("additional_info") or {}).get("nativerua")) or {}
        record = {"seq": seq, "step": info.get("step")}
        for key, value in state.items():
            if key.endswith(("_arm_joint_state", "_ee_pose", "_ee_joint_state")):
                record[key] = [round(float(v), 5) for v in np.asarray(value, float).reshape(-1)]
        if action is not None:
            record["action"] = {key: [round(float(v), 5) for v in values] for key, values in action.items()}
        self.rec.state(record)

    def public_state(self):
        return self._memory_state(self.bridge.state)

    def public_sdk_descriptor(self):
        """Describe the opened grasp-point SDK, never the native pad-TCP API."""
        if self.host is None or self.first is None:
            raise ValueError("Open the public robot SDK before requesting its contract")
        state = self.public_state()
        frame = state["pose_frame"]
        move = {"frame_id": frame, "tcp_frame": "nativerua_grasp_point",
                "pose_reference": "grasp_point", "position_unit": "m", "angle_unit": "degree",
                "orientation_convention": "robot.goto pitch/yaw/roll in the public episode frame",
                "flange_to_grasp_x_m": float(self.host.rig.grasp_reach),
                "target_types": ["Thing", "Spot", "ArmStatus"]}
        geometry = {"frame_id": frame, "position_unit": "m", "frame_argument": "implicit"}
        perception = {name: {} for name in ("image", "look", "camera")}
        perception.update(to_world=dict(geometry), to_pixel=dict(geometry))
        if self.perception and self.host.scene is not None:
            perception.update(find={}, measure={})
        return {"episode_id": state["episode_id"], "frame_id": frame,
                "arms": {arm: {"arm_argument": "explicit", "move_to": dict(move),
                               "gripper": {"opening_unit": "fraction_0_closed_1_open"}}
                         for arm in self.host.rig.arms}, "perception": perception}

    def _memory_state(self, native_state):
        """Project a copy to robot.goto's grasp reference, not the native pad TCP.

        Both the reference point and the axes differ. Apply the full rigid
        transform at the measured orientation; a fixed world-axis subtraction
        would be wrong after a wrist rotation. Native ACKs remain unchanged.
        """
        state = copy.deepcopy(native_state)
        rig = self.host.rig if self.host is not None else ROBODOJO
        for arm in state.get("arms", {}).values():
            native_pose = arm["pose"]
            flange = pose_from_xyzwxyz([*native_pose["position_m"], *native_pose["quaternion_wxyz"]]) @ self.bridge.tcp_to_flange
            grasp = slide(flange, rig.grasp_reach)
            quaternion = Rotation.from_matrix(grasp[:3, :3]).as_quat()[[3, 0, 1, 2]]
            arm["pose"] = {"position_m": grasp[:3, 3].tolist(), "quaternion_wxyz": quaternion.tolist()}
            # Per-arm labels survive MemoryService.public_context's compact
            # action projection, which keeps actual_arms but not state metadata.
            arm["pose_reference"] = "nativerua_grasp_point"
            arm["pose_axes"] = {"x": "approach", "y": "jaw_closing", "z": "approach_cross_jaw"}
            arm["pose_source"] = "rigid_projection_of_acknowledged_native_canonical_pad_tcp"
        state["pose_frame"] = "RoboDojo_episode_origin"
        return state

    def card(self, settings):
        text, used = cards.task_card(self.first)
        used["camera_calibration"] = "static_urdf_pinhole"
        used["segmentation_available"] = self.perception
        return text, used

    def public_snapshot(self):
        self.bridge.flush_capture()
        return copy.deepcopy(self.bridge.snapshot)

    def drain_public_events(self):
        events = []
        for kind, original in self.bridge.public_events:
            payload = copy.deepcopy(original)
            if kind == "state":
                payload = self._memory_state(payload)
            elif kind == "action":
                receipt = payload["receipt"]
                for key in ("before", "after"):
                    receipt[key] = self._memory_state(receipt[key])
                payload["receipt_source"] = {
                    "archive": str(self.bridge.artifacts / "actions.jsonl"),
                    "request_id": payload["request_id"],
                    "native_pose_reference": "nativerua_canonical_pad_tcp",
                    "memory_pose_reference": "nativerua_grasp_point",
                    "projection": "before/after arm poses only; joint commands, clocks and counters unchanged"}
            events.append((kind, payload))
        self.bridge.public_events.clear()
        return events

    @property
    def is_realtime(self):
        return bool(((getattr(self.native, "spec", None) or {}).get("backend") or {}).get("rua_realtime"))

    def spend_realtime_wait(self, seconds, what="model"):
        res = self.bridge.native.call("realtime_spend", seconds=float(seconds), what=str(what))
        if res.get("after") is not None:
            self.bridge.state = res["after"]
        if res.get("ended"):
            self.bridge.finished = True
        if res.get("unstable"):
            raise RuntimeError("infrastructure_failure: native evaluator marked layout unstable")
        return res

    def tools(self):
        return _ROBODOJO_TOOLS

    def nudge_text(self):
        return _ROBODOJO_NUDGE

    def finished_text(self):
        return "Finishing: the episode will end now."

    def over_text(self):
        return "The episode has ended."

    def conclude(self, timeout_s):
        return self._conclude("hexa_actor_ended")

    def conclude_ungraded(self, timeout_s):
        return self._conclude("infrastructure_failure")

    def _conclude(self, reason):
        if self.native_outcome is None:
            self.bridge.finished = True
            if self.bridge.fault:
                self.native_outcome = {"success": None, "score": None, "ungraded": True,
                    "terminal_reason": "infrastructure_failure", "last_known_public_state": self.public_state()}
                self.errors.append("Native simulator infrastructure failed: " + self.bridge.fault["code"])
            else:
                try:
                    self.native_outcome = self.bridge.native.call("finalize", reason=reason)
                except Exception as error:
                    self.bridge._fail(error)
                    self.native_outcome = {"success": None, "score": None, "ungraded": True,
                        "terminal_reason": "infrastructure_failure", "last_known_public_state": self.public_state()}
                    self.errors.append("Native final judgement was unavailable")
            _save(self.private_outcome_path, self.native_outcome)
        counters = self.native_outcome.get("counters", self.bridge.state.get("counters", {}))
        return {"success": self.native_outcome.get("success"),
                "progress": None if self.native_outcome.get("score") is None else 100 * self.native_outcome["score"],
                "step": counters.get("native_actions"), "step_limit": self.bridge.step_limit,
                **({"ungraded": True} if self.native_outcome.get("success") is None else {})}

    def close(self):
        try:
            if self.host is not None and self.host.scene is not None and not self._scene_closed:
                self._scene_closed = True
                self.host.scene.close()
        finally:
            try:
                if self.close_native and not self._native_closed:
                    self._native_closed = True
                    self.bridge.native.close(force=bool(self.bridge.fault))
            finally:
                slot_f = getattr(self, "_gpu_slot_file", None)
                if slot_f is not None:
                    self._gpu_slot_file = None
                    try:
                        import fcntl
                        fcntl.flock(slot_f.fileno(), fcntl.LOCK_UN)
                        slot_f.close()
                    except Exception:
                        pass


def _acquire_dojo_gpu_slot(spec):
    if not str(spec.get("episode_id", "")).startswith("noskills-robodojo-"):
        return None
    gpu_uuid = (spec.get("backend") or {}).get("gpu_uuid")
    if not gpu_uuid:
        return None
    import fcntl, subprocess, time
    sem_dir = Path("/dev/shm/nativerua-dojo-gpu-slots")
    sem_dir.mkdir(parents=True, exist_ok=True)
    while True:
        heavy = 0
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=gpu_uuid,used_gpu_memory", "--format=csv,noheader,nounits"],
                text=True, timeout=10,
            )
            for line in out.splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) == 2 and parts[0] == gpu_uuid and float(parts[1]) >= 1500.0:
                    heavy += 1
        except Exception:
            pass
        if heavy < 3:
            for idx in range(3):
                f = (sem_dir / f"{gpu_uuid}-slot{idx}.lock").open("a+")
                try:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return f
                except OSError:
                    f.close()
        time.sleep(3.0)


def create_session(spec, artifacts):
    """Registry entry: one existing-environment native worker and one reset."""
    artifacts = Path(artifacts).resolve()
    slot_f = _acquire_dojo_gpu_gpu = _acquire_dojo_gpu_slot(spec)
    try:
        native = NativeSession(spec, artifacts / "native")
        try:
            reset = native.call("reset", init_ref=spec.get("init"))
            sess = NativeRoboDojoSession(native, reset, artifacts / "bridge")
            sess._gpu_slot_file = slot_f
            return sess
        except BaseException:
            native.close(force=True)
            raise
    except BaseException:
        if slot_f is not None:
            try:
                import fcntl
                fcntl.flock(slot_f.fileno(), fcntl.LOCK_UN)
                slot_f.close()
            except Exception:
                pass
        raise
