"""Real Tianji bimanual adapters (read-only snapshot bridge & live NativeRUA operator).

Zero modifications to upstream `NativeRUA`:
  - `RealTianjiSnapshotBackend`: Read-only observation loader for live NativeRUA snapshot directories
    or live `create_session` read-only capture (zero actuation, safe for instant pure-RGB calibrated 3D tests).
  - `RealTianjiLiveBackend`: Wraps `NativeRUA`'s `tjfx` session + `Certified7DOFPlanner`
    (FCL swept self-collision, natural elbow-out 7-DOF IK, hardware absolute + relative torque guards)
    inside `tianji_rua`'s `CommandGate` (shared state_version, idempotency, 4-state receipt, HOLD latch).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from types import MappingProxyType
from typing import Any

import numpy as np

from ..active_vision import decode_png as _decode_png
from ..host_runtime import RawObservation
from ..schema import ArmId, ArmSnapshot, CameraCalibration, MotionCommand, ReceiptStatus

CAM_SENSOR_MAP: dict[str, str] = {
    "head": "cam_d435",
    "left_wrist": "cam_d405a",
    "right_wrist": "cam_d405b",
}

# Commissioned 7-axis joint torque envelope from nativerua-tianji-drawing/configs/drawing-load-protection.json
# and V6LiveRobot.TORQUE_LIMITS_NM (hardware-native fb_joint_sToq feedback, no wrist 6FT required).
COMMISSIONED_JOINT_TORQUE_LIMITS_NM: tuple[float, ...] = (30.0, 34.0, 26.0, 26.0, 10.0, 10.0, 8.0)


def load_public_strokes(path: str | Path) -> tuple[MappingProxyType, ...]:
    """Load immutable public drawing strokes (`STROKES`) matching Isaac `cat_rd` schema."""
    art = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(art, dict) and isinstance(art.get("layers"), list) and art["layers"]:
        layer = art["layers"][0]
        return tuple(
            MappingProxyType(
                {
                    "i": int(idx),
                    "g": str(gp),
                    "n": str(nm),
                    "mm": tuple((round(float(pt[0]) * 1000.0, 2), round(float(pt[1]) * 1000.0, 2)) for pt in pts),
                }
            )
            for idx, (pts, nm, gp) in enumerate(
                zip(layer["strokes"], layer["stroke_names"], layer["stroke_groups"])
            )
        )
    if isinstance(art, list):
        return tuple(
            MappingProxyType(
                {
                    "i": int(item["i"]),
                    "g": str(item["g"]),
                    "n": str(item["n"]),
                    "mm": tuple((float(pt[0]), float(pt[1])) for pt in item["mm"]),
                }
            )
            for item in art
        )
    raise ValueError(f"Unsupported strokes JSON schema in {path}")


def verify_joint_torque_snapshot(
    snap: dict[str, Any],
    *,
    limits_nm: tuple[float, ...] = COMMISSIONED_JOINT_TORQUE_LIMITS_NM,
    max_skew_s: float = 2.0,
    min_active_nm: float = 0.05,
) -> dict[str, Any]:
    """Validate live 7-axis joint-torque telemetry (`fb_joint_sToq`) on both arms.

    On TJFX stations without wrist 6-axis F/T (`6ft`) hardware, `est_cart_fn` is identically zero
    while 7-axis motor torque feedback (`load_feedback.joint_torque_nm`) is live and calibrated.
    This check verifies both arms report active, finite, error-free, synchronized joint torques
    strictly within the commissioned 7-axis limits before enabling or dispatching motion.
    """
    if not isinstance(snap, dict):
        raise RuntimeError("Live 7-axis joint torque check failed: missing station snapshot")
    arms_raw = snap.get("arms")
    if not isinstance(arms_raw, dict):
        raise RuntimeError("Live 7-axis joint torque check failed: missing arms telemetry")

    frames_raw = snap.get("frames") if isinstance(snap.get("frames"), dict) else {}
    frame_ns_list = [
        int(fmeta["captured_monotonic_ns"])
        for fmeta in frames_raw.values()
        if isinstance(fmeta, dict)
        and isinstance(fmeta.get("captured_monotonic_ns"), (int, float))
        and not isinstance(fmeta.get("captured_monotonic_ns"), bool)
    ]
    ref_frame_ns = max(frame_ns_list) if frame_ns_list else None

    faults: list[str] = []
    arms_summary: dict[str, dict[str, Any]] = {}
    wrench_active: dict[str, bool] = {}

    for side in ("left", "right"):
        arow = arms_raw.get(side)
        if not isinstance(arow, dict):
            faults.append(f"{side}: missing arm telemetry")
            continue
        lf = arow.get("load_feedback")
        if not isinstance(lf, dict):
            faults.append(f"{side}: missing load_feedback")
            continue

        err_code = lf.get("error_code")
        if err_code is not None and (isinstance(err_code, bool) or int(err_code) != 0):
            faults.append(f"{side}: nonzero controller error_code={err_code}")

        jt_raw = lf.get("joint_torque_nm")
        if not isinstance(jt_raw, (list, tuple)) or len(jt_raw) != 7:
            faults.append(f"{side}: missing 7-axis joint_torque_nm")
            continue

        jt: list[float] = []
        bad_val = False
        for val in jt_raw:
            if val is None or isinstance(val, bool) or not math.isfinite(float(val)):
                bad_val = True
                break
            jt.append(float(val))
        if bad_val:
            faults.append(f"{side}: non-finite joint_torque_nm")
            continue

        max_abs = max(abs(v) for v in jt)
        if max_abs <= min_active_nm:
            faults.append(f"{side}: all-zero joint_torque_nm (max_abs={max_abs:.4f} Nm <= {min_active_nm} Nm)")

        for idx, (val, lim) in enumerate(zip(jt, limits_nm), 1):
            if abs(val) >= lim:
                faults.append(f"{side}: J{idx} torque {val:.2f} Nm >= limit {lim:.1f} Nm")

        lf_ns = lf.get("received_monotonic_ns")
        if lf_ns is None:
            lf_ns = lf.get("captured_monotonic_ns")
        if (
            ref_frame_ns is not None
            and isinstance(lf_ns, (int, float))
            and not isinstance(lf_ns, bool)
        ):
            skew_s = abs(int(lf_ns) - ref_frame_ns) * 1e-9
            if skew_s > max_skew_s:
                faults.append(f"{side}: stale joint_torque_nm (frame skew {skew_s:.2f}s > {max_skew_s:.2f}s)")

        ep = lf.get("endpoint_disturbance_raw")
        wrench_active[side] = bool(
            isinstance(ep, (list, tuple))
            and len(ep) == 6
            and any(
                v is not None
                and not isinstance(v, bool)
                and math.isfinite(float(v))
                and abs(float(v)) > 1e-6
                for v in ep
            )
        )
        arms_summary[side] = {
            "error_code": int(err_code) if err_code is not None and not isinstance(err_code, bool) else None,
            "max_abs_nm": round(max_abs, 4),
            "joint_torque_nm": [round(v, 4) for v in jt],
            "endpoint_wrench_active": wrench_active[side],
        }

    if faults:
        raise RuntimeError("Live 7-axis joint torque check failed: " + "; ".join(faults))

    return {
        "healthy": True,
        "mode": "joint_torque_7axis",
        "limits_nm": list(limits_nm),
        "endpoint_wrench_present": all(wrench_active.get(s, False) for s in ("left", "right")),
        "arms": arms_summary,
    }


def _tcp_rpy_deg(row: dict[str, Any]) -> tuple[float, float, float] | None:
    angles = row.get("tcp_rpy_deg")
    if angles is None:
        # The Tianji SDK returns pitch, yaw, roll.
        native = row.get("angles")
        if native is None or len(native) != 3:
            return None
        angles = (native[2], native[0], native[1])
    if len(angles) != 3 or any(v is None or not math.isfinite(float(v)) for v in angles):
        return None
    return float(angles[0]), float(angles[1]), float(angles[2])


class RealTianjiSnapshotBackend:
    """Read-only backend loading a published NativeRUA Tianji snapshot directory (zero hardware motion).

    Supports snapshot directories produced by `tjfx_observe.sh` / `v6_r1_real_*` runs containing:
      - `snapshot.json` (or `meta.json`) with per-sensor `K`, `distortion_coeffs`, `T_base_optical` /
        `optical`, `width`, `height`, and `arms.{left,right}.{q_deg, tcp_xyz, load_feedback}`
      - `<sensor>.png` / `<cam>.png` RGB frames (and optional `<sensor>_depth.npy` / `.png` depth in mm)
    """

    def __init__(
        self,
        snapshot_dir: str | Path,
        *,
        calib_rev: str | None = None,
        task_artifacts: dict[str, Any] | None = None,
    ) -> None:
        self.snapshot_dir = Path(snapshot_dir)
        self._calib_rev_override = calib_rev
        self._task_artifacts: dict[str, Any] = dict(task_artifacts or {})

    def task_artifacts(self) -> dict[str, Any]:
        return dict(self._task_artifacts)

    def capture_raw(self, cameras: tuple[str, ...] | None = None) -> RawObservation:
        meta_path = None
        for cand in ("snapshot.json", "meta.json", "obs.json"):
            p = self.snapshot_dir / cand
            if p.is_file():
                meta_path = p
                break
        if meta_path is None:
            raise FileNotFoundError(f"No snapshot metadata JSON found in {self.snapshot_dir}")
        snap = json.loads(meta_path.read_text(encoding="utf-8"))
        calib_rev = self._calib_rev_override or str(snap.get("snapshot_id") or snap.get("calib_rev") or self.snapshot_dir.name)
        now_s = float(snap.get("timestamp_s") or time.time())

        frames_meta = snap.get("frames") or snap.get("cameras") or {}
        selected = tuple(cameras) if cameras is not None else tuple(CAM_SENSOR_MAP.keys())

        rgb_map: dict[str, np.ndarray] = {}
        depth_map: dict[str, np.ndarray | None] = {}
        calibs: dict[str, CameraCalibration] = {}
        ts_map: dict[str, float] = {}

        for cid in selected:
            sensor = CAM_SENSOR_MAP.get(cid, cid)
            fmeta = frames_meta.get(sensor) or frames_meta.get(cid)
            if fmeta is None:
                continue
            img_path = None
            raw_rgb = fmeta.get("rgb_path") or fmeta.get("image_path")
            cand_names = [
                raw_rgb,
                Path(raw_rgb).name if raw_rgb else None,
                f"{sensor}.png",
                f"{sensor}.jpg",
                f"{cid}.png",
                f"{cid}.jpg",
                f"{sensor}_rgb.png",
                f"{cid}_rgb.png",
            ]
            for name in cand_names:
                if not name:
                    continue
                p = Path(name) if Path(name).is_absolute() else (self.snapshot_dir / name)
                if p.is_file():
                    img_path = p
                    break
            if img_path is None:
                continue
            raw_bytes = img_path.read_bytes()
            claimed_sha = str(fmeta.get("rgb_sha256") or "")
            if claimed_sha:
                import hashlib

                actual_sha = hashlib.sha256(raw_bytes).hexdigest()
                if actual_sha != claimed_sha:
                    raise RuntimeError(f"Snapshot RGB SHA-256 mismatch for {sensor}: {actual_sha} != {claimed_sha}")
            rgb = _decode_png(raw_bytes)
            h, w = rgb.shape[:2]

            # Optional aligned depth map (meters float32 .npy or uint16 mm .png)
            depth_arr: np.ndarray | None = None
            for dname in (f"{sensor}_depth.npy", f"{cid}_depth.npy", f"{sensor}_depth_mm.png", f"{cid}_depth_mm.png"):
                dp = self.snapshot_dir / dname
                if dp.is_file():
                    if dp.suffix == ".npy":
                        depth_arr = np.load(dp).astype(np.float32)
                    else:
                        import cv2

                        raw_d = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED)
                        if raw_d is not None:
                            depth_arr = raw_d.astype(np.float32) / 1000.0
                    break

            K = fmeta.get("K") or fmeta.get("intrinsics") or [[600.0, 0.0, w / 2.0], [0.0, 600.0, h / 2.0], [0.0, 0.0, 1.0]]
            T = (
                fmeta.get("T_episode_camera")
                or fmeta.get("T_base_optical")
                or fmeta.get("T_base_cam")
                or fmeta.get("optical")
                or np.eye(4).tolist()
            )
            coeffs = fmeta.get("distortion_coeffs") or fmeta.get("coeffs") or []
            mono_ns = fmeta.get("captured_monotonic_ns")
            cam_ts = float(mono_ns) * 1e-9 if mono_ns is not None else float(fmeta.get("timestamp_s") or now_s)

            rgb_map[cid] = rgb
            depth_map[cid] = depth_arr
            ts_map[cid] = cam_ts
            calibs[cid] = CameraCalibration(
                camera_id=cid,
                width=int(fmeta.get("width") or w),
                height=int(fmeta.get("height") or h),
                K=tuple(tuple(float(v) for v in r) for r in K),  # type: ignore[arg-type]
                dist_coeffs=tuple(float(v) for v in coeffs),
                T_base_cam=tuple(tuple(float(v) for v in r) for r in T),  # type: ignore[arg-type]
                calib_rev=calib_rev,
                captured_at_s=cam_ts,
            )

        arms_raw = snap.get("arms") or {}
        arms: dict[ArmId, ArmSnapshot] = {}
        for side in ("left", "right"):
            arow = arms_raw.get(side) or {}
            tcp = arow.get("tcp_xyz") or arow.get("at") or (0.36, 0.25 if side == "left" else -0.25, 0.90)
            q_deg = arow.get("q_deg") or arow.get("joints_deg") or (0.0,) * 7
            lf = arow.get("load_feedback") or {}
            jt = lf.get("joint_torque_nm") or ()
            grip = arow.get("gripper_width_m")
            if grip is None:
                op = arow.get("gripper")
                if isinstance(op, dict):
                    pn = op.get("position_norm", op.get("opening", 1.0))
                    grip = float(pn) * 0.08 if pn is not None else 0.08
                else:
                    grip = float(op) * 0.08 if op is not None else 0.08
            arms[side] = ArmSnapshot(
                arm=side,
                joints_deg=tuple(float(v) for v in q_deg),
                tcp_xyz=(float(tcp[0]), float(tcp[1]), float(tcp[2])),
                tcp_rpy_deg=_tcp_rpy_deg(arow),
                gripper_width_m=float(grip),
                holding=bool(arow.get("holding", False)),
                joint_torque_nm=tuple(float(v) for v in jt),
            )

        return RawObservation(
            calib_rev=calib_rev,
            captured_at_s=now_s,
            rgb_by_cam=rgb_map,
            depth_by_cam=depth_map,
            calibs=calibs,
            camera_timestamps_s=ts_map,
            arms=arms,
        )

    def execute_command(
        self,
        cmd: MotionCommand,
        target_xyz: tuple[float, float, float] | None,
    ) -> tuple[ReceiptStatus, str, dict[str, Any], dict[ArmId, ArmSnapshot] | None]:
        return (
            ReceiptStatus.REJECTED,
            "readonly_snapshot_backend_motion_disabled",
            {"action": cmd.action, "arm": cmd.arm},
            None,
        )


def _station_observation(
    session: Any, arm_state: dict[str, dict[str, Any]], calib_rev: str, cameras: tuple[str, ...] | None,
) -> RawObservation:
    """Read the images, calibration and joint feedback of the sample that produced arm_state."""
    snap = session.snapshot
    frames_meta = snap.get("frames") or {}
    arms_raw = snap.get("arms") or {}
    urai = getattr(session, "urai", None)
    now_s = time.time()
    selected = cameras if cameras is not None else tuple(CAM_SENSOR_MAP)

    rgb_map: dict[str, np.ndarray] = {}
    depth_map: dict[str, np.ndarray | None] = {}
    calibs: dict[str, CameraCalibration] = {}
    ts_map: dict[str, float] = {}

    for cid in selected:
        sensor = CAM_SENSOR_MAP.get(cid, cid)
        if sensor not in session.images or sensor not in frames_meta:
            continue
        fmeta = frames_meta[sensor]
        rgb = np.asarray(session.images[sensor], dtype=np.uint8).copy()
        h, w = rgb.shape[:2]
        K = fmeta.get("K")
        if K is None:
            raise ValueError(f"No measured camera intrinsics for {sensor}")
        T_opt = fmeta.get("T_episode_camera")
        if T_opt is None and urai is not None:
            T_opt = urai._optical(sensor)
        if T_opt is None:
            raise ValueError(f"No measured camera extrinsics for {sensor}")
        coeffs = list(fmeta.get("distortion_coeffs") or [])
        mono_ns = fmeta.get("captured_monotonic_ns")
        cam_ts = float(mono_ns) * 1e-9 if mono_ns is not None else now_s

        rgb_map[cid] = rgb
        depth = fmeta.get("depth_m")
        depth_map[cid] = None if depth is None else np.asarray(depth, dtype=np.float32).copy()
        ts_map[cid] = cam_ts
        calibs[cid] = CameraCalibration(
            camera_id=cid,
            width=int(fmeta.get("width") or w),
            height=int(fmeta.get("height") or h),
            K=tuple(tuple(float(v) for v in r) for r in K),  # type: ignore[arg-type]
            dist_coeffs=tuple(float(v) for v in coeffs),
            T_base_cam=tuple(tuple(float(v) for v in r) for r in T_opt),  # type: ignore[arg-type]
            calib_rev=calib_rev,
            captured_at_s=cam_ts,
        )

    arms: dict[ArmId, ArmSnapshot] = {}
    for side in ("left", "right"):
        arow = arms_raw.get(side) or {}
        urow = arm_state.get(side) or {}
        tcp = urow.get("at")
        if tcp is None:
            tcp = arow.get("tcp_xyz")
        q_deg = arow.get("q_deg")
        if tcp is None or len(tcp) != 3 or q_deg is None or len(q_deg) != 7:
            raise ValueError(f"Incomplete measured pose or joint feedback for {side} arm")
        if not all(v is not None and math.isfinite(float(v)) for v in (*tcp, *q_deg)):
            raise ValueError(f"Invalid measured pose or joint feedback for {side} arm")
        lf = arow.get("load_feedback") or {}
        jt = lf.get("joint_torque_nm") or ()
        if len(jt) != 7 or not all(v is not None and math.isfinite(float(v)) for v in jt):
            jt = ()
        grip = 0.08
        op = urow.get("gripper")
        if urow.get("width_m") is not None:
            grip = float(urow["width_m"])
        elif op is not None and urai is not None and getattr(urai, "world", None) is not None:
            try:
                grip = float(urai.world.jaw_width(side, float(op)))
            except Exception:
                grip = float(op) * 0.08
        elif isinstance(arow.get("gripper"), dict):
            pn = arow["gripper"].get("position_norm", arow["gripper"].get("opening", 1.0))
            grip = float(pn) * 0.08 if pn is not None else 0.08
        arms[side] = ArmSnapshot(
            arm=side,
            joints_deg=tuple(float(v) for v in q_deg),
            tcp_xyz=(float(tcp[0]), float(tcp[1]), float(tcp[2])),
            tcp_rpy_deg=_tcp_rpy_deg(urow) or _tcp_rpy_deg(arow),
            gripper_width_m=float(grip),
            holding=bool(urow.get("holding", False)),
            joint_torque_nm=tuple(float(v) for v in jt),
        )

    return RawObservation(
        calib_rev=calib_rev,
        captured_at_s=now_s,
        rgb_by_cam=rgb_map,
        depth_by_cam=depth_map,
        calibs=calibs,
        camera_timestamps_s=ts_map,
        arms=arms,
    )


class RealTianjiJointObsBackend:
    """Live read-only backend backed by NativeRUA's `TianjiSession(profile='joint_observation')`.

    Reads live 3-camera RealSense RGB frames, live Marvin 7-DOF encoders, and calibrated
    `T_episode_camera` extrinsics via `tjfx_station_owner.py`. Motion is structurally disabled
    (servos are never enabled; `execute_command` always returns REJECTED).
    """

    def __init__(
        self,
        session: Any,
        *,
        calib_rev: str = "tianji_live_joint_obs_v1",
        task_artifacts: dict[str, Any] | None = None,
    ) -> None:
        self.session = session
        self.calib_rev = calib_rev
        self._task_artifacts: dict[str, Any] = dict(task_artifacts or {})

    def task_artifacts(self) -> dict[str, Any]:
        return dict(self._task_artifacts)

    def capture_raw(self, cameras: tuple[str, ...] | None = None) -> RawObservation:
        urai = getattr(self.session, "urai", None)
        if urai is None:
            self.session._refresh()
            arm_state = {}
        else:
            arm_state = urai.state()["arms"]  # Refreshes the station snapshot and images together.
        snap = self.session.snapshot
        revision = str(snap.get("calib_rev") or snap.get("snapshot_id") or self.calib_rev)
        return _station_observation(self.session, arm_state, revision, cameras)

    def execute_command(
        self,
        cmd: MotionCommand,
        target_xyz: tuple[float, float, float] | None,
    ) -> tuple[ReceiptStatus, str, dict[str, Any], dict[ArmId, ArmSnapshot] | None]:
        return (
            ReceiptStatus.REJECTED,
            "live_readonly_joint_observation_motion_disabled",
            {"action": cmd.action, "arm": cmd.arm},
            None,
        )


def _motion_failure(
    receipt: dict[str, Any], *, dry_run: bool, fallback: str, earlier_motion: bool = False
) -> tuple[ReceiptStatus, str] | None:
    reached = receipt.get("reached")
    if not isinstance(reached, (bool, np.bool_)):
        if dry_run:
            return ReceiptStatus.REJECTED, "missing_planner_receipt"
        return ReceiptStatus.OUTCOME_UNKNOWN, "missing_motion_receipt"
    if reached:
        return None
    notes = receipt.get("notes") or []
    reason = str(notes[0]) if notes else fallback
    if dry_run or (not earlier_motion and receipt.get("moved") is False):
        return ReceiptStatus.REJECTED, reason
    return ReceiptStatus.OUTCOME_UNKNOWN, f"partial_motion:{reason}"


def _relative_torque_guard_nm(cmd: MotionCommand) -> float | None:
    """Enable relative delta-torque guard only for contact probing or an explicit tighter cap.

    On the real 7-DOF Tianji arm, free-space reorientations (`contact_expected=False` with the
    default `max_delta_torque_nm=5.0`) naturally shift static gravity torque by >5 Nm on J1/J2.
    Real-time absolute 7-axis torque limits (`COMMISSIONED_JOINT_TORQUE_LIMITS_NM`) remain enforced
    before and after every streaming chunk by `V6LiveRobot._check_torques`.
    """
    if cmd.contact_expected or float(cmd.max_delta_torque_nm) < 5.0:
        return float(cmd.max_delta_torque_nm)
    return None


class RealTianjiLiveBackend:
    """Live bimanual Tianji adapter wrapping an active `NativeRUA` `V6LiveRobot` / `tjfx` session.

    Zero modifications to upstream `NativeRUA`: delegates physical FCL-swept 7-DOF IK and
    hardware torque monitoring to the certified live robot wrapper while enforcing `tianji_rua`'s
    `CommandGate`, `PROTECTIVE_STOP` / `OUTCOME_UNKNOWN` -> `HOLD` latches, and 3D metrology.
    """

    def __init__(
        self,
        live_robot: Any,
        *,
        allow_motion: bool = False,
        calib_rev: str = "tianji_live_v1",
        task_artifacts: dict[str, Any] | None = None,
    ) -> None:
        self.live_robot = live_robot
        self.allow_motion = bool(allow_motion)
        self.calib_rev = calib_rev
        self._task_artifacts: dict[str, Any] = dict(task_artifacts or {})

    def task_artifacts(self) -> dict[str, Any]:
        return dict(self._task_artifacts)

    def capture_raw(self, cameras: tuple[str, ...] | None = None) -> RawObservation:
        state = self.live_robot.state()  # One native read for both arms and all cameras.
        arms = {side: vars(state[side]) for side in ("left", "right")}
        return _station_observation(self.live_robot.session, arms, self.calib_rev, cameras)

    def execute_command(
        self,
        cmd: MotionCommand,
        target_xyz: tuple[float, float, float] | None,
    ) -> tuple[ReceiptStatus, str, dict[str, Any], dict[ArmId, ArmSnapshot] | None]:
        if not self.allow_motion and not cmd.dry_run:
            return ReceiptStatus.REJECTED, "live_motion_disabled_pass_allow_motion", {}, None
        if cmd.dry_run and cmd.action in ("home", "gripper"):
            return ReceiptStatus.REJECTED, f"dry_run_unsupported:{cmd.action}", {}, None
        if not cmd.dry_run and cmd.action in ("move_to_estimate", "move_relative", "move_path", "home"):
            sess = getattr(self.live_robot, "session", None)
            snap = getattr(sess, "snapshot", None) if sess is not None else None
            if isinstance(snap, dict) and isinstance(snap.get("arms"), dict):
                try:
                    verify_joint_torque_snapshot(snap)
                except RuntimeError as exc:
                    return ReceiptStatus.PROTECTIVE_STOP, f"pre_move_torque_guard:{exc}", {}, None
        try:
            if cmd.action in ("move_to_estimate", "move_relative"):
                assert target_xyz is not None
                kwargs: dict[str, Any] = {
                    "path": cmd.path_mode,
                    "dry_run": bool(cmd.dry_run),
                    "torque_guard_delta_nm": _relative_torque_guard_nm(cmd),
                }
                if cmd.rpy_deg is not None and len(cmd.rpy_deg) == 3:
                    kwargs["roll"] = float(cmd.rpy_deg[0])
                    kwargs["pitch"] = float(cmd.rpy_deg[1])
                    kwargs["yaw"] = float(cmd.rpy_deg[2])
                raw = self.live_robot.goto(cmd.arm, list(target_xyz), **kwargs)
                res = raw if isinstance(raw, dict) else {}
                telemetry = {"target_xyz_m": list(target_xyz), **res} if cmd.dry_run else dict(res)
                aborted = str(res.get("aborted") or "")
                if aborted:
                    if not cmd.dry_run and cmd.contact_expected and "relative_torque_guard" in aborted:
                        obs = self.capture_raw()
                        return (
                            ReceiptStatus.COMPLETED,
                            f"expected_contact:{aborted}",
                            {"res": dict(res), "arms": {k: v.to_public_dict() for k, v in obs.arms.items()}},
                            obs.arms,
                        )
                    return ReceiptStatus.PROTECTIVE_STOP, f"hardware_abort:{aborted}", telemetry, None
                failure = _motion_failure(
                    res, dry_run=cmd.dry_run, fallback="dry_run_unreachable" if cmd.dry_run else "planner_rejected"
                )
                if failure is not None:
                    return failure[0], failure[1], telemetry, None
                if cmd.dry_run:
                    return ReceiptStatus.COMPLETED, "dry_run_reachable", telemetry, None
            elif cmd.action == "move_path":
                assert target_xyz is not None
                anchor = np.asarray(target_xyz, dtype=np.float64)
                earlier_motion = False
                for off in cmd.waypoints_offsets:
                    wp = (anchor + np.asarray(off, dtype=np.float64)).tolist()
                    kwargs_p: dict[str, Any] = {
                        "path": str(cmd.path_mode or "line"),
                        "dry_run": bool(cmd.dry_run),
                        "torque_guard_delta_nm": _relative_torque_guard_nm(cmd),
                    }
                    if cmd.rpy_deg is not None and len(cmd.rpy_deg) == 3:
                        kwargs_p["roll"] = float(cmd.rpy_deg[0])
                        kwargs_p["pitch"] = float(cmd.rpy_deg[1])
                        kwargs_p["yaw"] = float(cmd.rpy_deg[2])
                    raw = self.live_robot.goto(cmd.arm, wp, **kwargs_p)
                    res = raw if isinstance(raw, dict) else {}
                    aborted = str(res.get("aborted") or "")
                    if aborted:
                        return ReceiptStatus.PROTECTIVE_STOP, f"hardware_abort:{aborted}", dict(res), None
                    failure = _motion_failure(
                        res, dry_run=cmd.dry_run, fallback="move_path_segment_failed", earlier_motion=earlier_motion
                    )
                    if failure is not None:
                        return failure[0], failure[1], dict(res), None
                    earlier_motion = earlier_motion or res.get("moved") is not False
                if cmd.dry_run:
                    return ReceiptStatus.COMPLETED, "dry_run_path_reachable", {"n_waypoints": len(cmd.waypoints_offsets)}, None
            elif cmd.action == "gripper":
                self.live_robot.gripper(cmd.arm, float(cmd.gripper_opening) if cmd.gripper_opening is not None else 1.0)
            elif cmd.action == "home":
                raw = self.live_robot.home(cmd.arm)
                res = raw if isinstance(raw, dict) else {}
                aborted = str(res.get("aborted") or "")
                if aborted:
                    return ReceiptStatus.PROTECTIVE_STOP, f"home_abort:{aborted}", dict(res), None
                failure = _motion_failure(res, dry_run=False, fallback="home_not_reached")
                if failure is not None:
                    return failure[0], failure[1], dict(res), None
            else:
                return ReceiptStatus.REJECTED, f"unsupported_action:{cmd.action}", {}, None
        except RuntimeError as exc:
            msg = str(exc)
            if "torque" in msg.lower() or "fcl" in msg.lower() or "collision" in msg.lower():
                return ReceiptStatus.PROTECTIVE_STOP, msg, {}, None
            return ReceiptStatus.OUTCOME_UNKNOWN, msg, {}, None

        obs = self.capture_raw()
        return ReceiptStatus.COMPLETED, "ok", {"arms": {k: v.to_public_dict() for k, v in obs.arms.items()}}, obs.arms
