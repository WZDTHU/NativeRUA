"""Native bimanual safety state machine, capability handle authority, and motion gate.

Core guarantees:
  - Both left & right arms share a monotonic `state_version` and active `hold_state`.
  - Every `SceneRef`, `SupportPlane`, and `PointEstimate` is HMAC-signed by this session's host key;
    forged, foreign-session, or stale handles are rejected before touching any actuator.
  - Every `MotionCommand` has an idempotent `command_id` — retries return the stored receipt
    without double-executing physical motion.
  - Motion targeting an estimate checks: `quality_ok`, `state_version` freshness, bounded local
    offset (`<= max_offset_m`), tabletop Z floor, workspace box, and cross-arm swept capsule clearance.
  - `PROTECTIVE_STOP` or `OUTCOME_UNKNOWN` immediately latches `HOLD`; all subsequent motions are
    rejected until a fresh `capture()` re-anchors both arms' state.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import hmac
import math
import secrets
from typing import Any, Callable

import numpy as np

from .schema import (
    ArmId,
    ArmSnapshot,
    CommandReceipt,
    MotionCommand,
    PointEstimate,
    ReceiptStatus,
    SceneRef,
    SupportPlane,
)


def _segment_distance_3d(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> float:
    """Exact minimum Euclidean distance between two 3D line segments [a0, a1] and [b0, b1]."""
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    denom = a * c - b * b
    eps = 1e-10
    s_n, s_d = 0.0, denom
    t_n, t_d = 0.0, denom

    if denom < eps:
        s_n, s_d = 0.0, 1.0
        t_n, t_d = e, c
    else:
        s_n = b * e - c * d
        t_n = a * e - b * d
        if s_n < 0.0:
            s_n = 0.0
            t_n = e
            t_d = c
        elif s_n > s_d:
            s_n = s_d
            t_n = e + b
            t_d = c

    if t_n < 0.0:
        t_n = 0.0
        if -d < 0.0:
            s_n = 0.0
        elif -d > a:
            s_n = s_d
        else:
            s_n = -d
            s_d = a
    elif t_n > t_d:
        t_n = t_d
        if (-d + b) < 0.0:
            s_n = 0.0
        elif (-d + b) > a:
            s_n = s_d
        else:
            s_n = -d + b
            s_d = a

    sc = 0.0 if abs(s_n) < eps else (s_n / s_d if abs(s_d) > eps else 0.0)
    tc = 0.0 if abs(t_n) < eps else (t_n / t_d if abs(t_d) > eps else 0.0)
    diff = w + sc * u - tc * v
    return float(np.linalg.norm(diff))


class CommandGate:
    """Host-side safety gate and capability handle authority for dual-arm execution."""

    def __init__(
        self,
        *,
        session_id: str | None = None,
        workspace_min: tuple[float, float, float] = (0.15, -0.60, 0.55),
        workspace_max: tuple[float, float, float] = (0.95, 0.60, 1.35),
        table_z_floor_m: float = 0.58,
        max_local_offset_m: float = 0.25,
        min_arm_clearance_m: float = 0.09,
        max_stale_versions: int = 0,
    ) -> None:
        self.session_id = session_id or f"sess_{secrets.token_hex(6)}"
        self._secret = secrets.token_bytes(32)
        self.workspace_min = np.asarray(workspace_min, dtype=np.float64)
        self.workspace_max = np.asarray(workspace_max, dtype=np.float64)
        self.table_z_floor_m = float(table_z_floor_m)
        self.max_local_offset_m = float(max_local_offset_m)
        self.min_arm_clearance_m = float(min_arm_clearance_m)
        self.max_stale_versions = int(max_stale_versions)

        self.state_version: int = 0
        self.active_calib_rev: str = ""
        self.hold_active: bool = False
        self.hold_reason: str = ""
        self.arms: dict[ArmId, ArmSnapshot] = {}

        self._scenes: dict[str, SceneRef] = {}
        self._planes: dict[str, SupportPlane] = {}
        self._estimates: dict[str, PointEstimate] = {}
        self._receipts: dict[str, CommandReceipt] = {}
        self._seq: int = 0

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}_{self._seq:04d}"

    def _sign(self, kind: str, obj_id: str, state_version: int, calib_rev: str) -> str:
        payload = f"{self.session_id}|{kind}|{obj_id}|{state_version}|{calib_rev}".encode("utf-8")
        return hmac.new(self._secret, payload, hashlib.sha256).hexdigest()[:24]

    def register_scene(self, scene: SceneRef) -> SceneRef:
        """Register a freshly captured scene, clearing any latched HOLD and updating dual-arm state."""
        self.state_version += 1
        self.active_calib_rev = scene.calib_rev
        self.arms = dict(scene.arms)
        if self.hold_active:
            self.hold_active = False
            self.hold_reason = ""
        sig = self._sign("scene", scene.scene_id, self.state_version, scene.calib_rev)
        signed = replace(scene, state_version=self.state_version, host_sig=sig)
        self._scenes[signed.scene_id] = signed
        return signed

    def register_plane(self, plane: SupportPlane) -> SupportPlane:
        sig = self._sign("plane", plane.plane_id, plane.state_version, plane.calib_rev)
        signed = replace(plane, host_sig=sig)
        self._planes[signed.plane_id] = signed
        return signed

    def verify_plane(self, plane: SupportPlane) -> tuple[bool, str]:
        stored = self._planes.get(plane.plane_id)
        if stored is None:
            return False, "forged_or_unknown_support_plane"
        expected = self._sign("plane", stored.plane_id, stored.state_version, stored.calib_rev)
        if not hmac.compare_digest(plane.host_sig, expected):
            return False, "invalid_support_plane_signature"
        if not stored.quality_ok:
            return False, f"invalid_support_plane:{stored.reject_reason}"
        if stored.calib_rev != self.active_calib_rev:
            return False, "stale_support_plane_calibration_rev"
        return True, "ok"

    def register_estimate(self, est: PointEstimate) -> PointEstimate:
        sig = self._sign("estimate", est.estimate_id, est.state_version, est.calib_rev)
        signed = replace(est, host_sig=sig)
        self._estimates[signed.estimate_id] = signed
        return signed

    def verify_scene(self, scene: SceneRef) -> tuple[bool, str]:
        stored = self._scenes.get(scene.scene_id)
        if stored is None:
            return False, "forged_or_unknown_scene_ref"
        expected = self._sign("scene", scene.scene_id, stored.state_version, stored.calib_rev)
        if not hmac.compare_digest(scene.host_sig, expected):
            return False, "invalid_scene_signature"
        if scene.calib_rev != self.active_calib_rev:
            return False, "stale_calibration_rev"
        if (self.state_version - stored.state_version) > self.max_stale_versions:
            return False, f"stale_scene_version:{stored.state_version}<{self.state_version}"
        return True, "ok"

    def verify_estimate(self, estimate_or_id: PointEstimate | str) -> tuple[PointEstimate | None, str]:
        if isinstance(estimate_or_id, str):
            stored = self._estimates.get(estimate_or_id)
            if stored is None:
                return None, "unknown_or_forged_estimate_id"
            est = stored
        elif isinstance(estimate_or_id, PointEstimate):
            stored = self._estimates.get(estimate_or_id.estimate_id)
            if stored is None:
                return None, "forged_point_estimate"
            expected = self._sign("estimate", stored.estimate_id, stored.state_version, stored.calib_rev)
            if not hmac.compare_digest(estimate_or_id.host_sig, expected):
                return None, "invalid_estimate_signature"
            est = stored
        else:
            return None, "invalid_target_type_must_be_host_signed_estimate"

        if not est.quality_ok or est.xyz_m is None:
            return None, f"estimate_quality_rejected:{est.reject_reason or 'quality_ok_false'}"
        if est.calib_rev != self.active_calib_rev:
            return None, "stale_estimate_calibration_rev"
        if (self.state_version - est.state_version) > self.max_stale_versions:
            return None, f"stale_estimate_version:{est.state_version}<{self.state_version}"
        return est, "ok"

    def _check_swept_clearance(self, arm: ArmId, start_xyz: np.ndarray, goal_xyz: np.ndarray) -> tuple[bool, str]:
        other_arm: ArmId = "right" if arm == "left" else "left"
        other = self.arms.get(other_arm)
        if other is None:
            return True, "ok"
        other_pts = list(other.link_points_base) if other.link_points_base else [other.tcp_xyz]
        if len(other_pts) == 1:
            other_segs = [(np.asarray(other_pts[0], dtype=np.float64), np.asarray(other_pts[0], dtype=np.float64))]
        else:
            other_segs = [
                (np.asarray(pa, dtype=np.float64), np.asarray(pb, dtype=np.float64))
                for pa, pb in zip(other_pts[:-1], other_pts[1:])
            ]
        min_d = float("inf")
        for b0, b1 in other_segs:
            d = _segment_distance_3d(start_xyz, goal_xyz, b0, b1)
            if d < min_d:
                min_d = d
        if min_d < self.min_arm_clearance_m:
            return False, f"cross_arm_swept_collision:{min_d:.3f}m<{self.min_arm_clearance_m:.3f}m"
        return True, "ok"

    def _check_target_bounds(self, xyz: np.ndarray) -> tuple[bool, str]:
        if float(xyz[2]) < self.table_z_floor_m:
            return False, f"below_table_z_floor:{xyz[2]:.4f}m<{self.table_z_floor_m:.4f}m"
        if np.any(xyz < self.workspace_min) or np.any(xyz > self.workspace_max):
            return False, f"outside_workspace_bounds:{[round(float(v), 4) for v in xyz]}"
        return True, "ok"

    def record_rejection(self, command_id: str, reason: str, telemetry: dict[str, Any] | None = None) -> CommandReceipt:
        """Record a gate-level rejection in the idempotency ledger without invoking actuators."""
        if command_id in self._receipts:
            return replace(self._receipts[command_id], deduplicated=True)
        rec = CommandReceipt(
            command_id=command_id,
            status=ReceiptStatus.REJECTED,
            state_version_before=self.state_version,
            state_version_after=self.state_version,
            hold_active=self.hold_active,
            reason=reason,
            telemetry=telemetry or {},
        )
        self._receipts[command_id] = rec
        return rec

    def execute(
        self,
        cmd: MotionCommand,
        executor: Callable[[MotionCommand, tuple[float, float, float] | None], tuple[ReceiptStatus, str, dict[str, Any], dict[ArmId, ArmSnapshot] | None]],
    ) -> CommandReceipt:
        """Validate, deduplicate, safety-gate, and execute a bimanual command."""
        # 1. Idempotency check (skipped for read-only dry_run reachability pre-checks)
        if not cmd.dry_run and cmd.command_id in self._receipts:
            prev = self._receipts[cmd.command_id]
            return replace(prev, deduplicated=True)

        v_before = self.state_version

        def _reject(reason: str, telemetry: dict[str, Any] | None = None) -> CommandReceipt:
            rec = CommandReceipt(
                command_id=cmd.command_id,
                status=ReceiptStatus.REJECTED,
                state_version_before=v_before,
                state_version_after=self.state_version,
                hold_active=self.hold_active,
                reason=reason,
                dry_run=bool(cmd.dry_run),
                telemetry=telemetry or {},
            )
            if not cmd.dry_run:
                self._receipts[cmd.command_id] = rec
            return rec

        # 2. HOLD state check (blocks ALL actuator commands after protective_stop / outcome_unknown)
        if self.hold_active:
            return _reject(f"gate_in_hold_requires_fresh_capture:{self.hold_reason}")

        if cmd.arm not in ("left", "right"):
            return _reject(f"invalid_arm:{cmd.arm}")

        # 3. Compute & validate target XYZ for motion actions
        target_xyz: tuple[float, float, float] | None = None
        if cmd.action == "move_to_estimate":
            if not cmd.target_ref_id:
                return _reject("missing_target_ref_id")
            est, err = self.verify_estimate(cmd.target_ref_id)
            if est is None or est.xyz_m is None:
                return _reject(err)
            off = np.asarray(cmd.local_offset_m, dtype=np.float64)
            off_norm = float(np.linalg.norm(off))
            if off_norm > self.max_local_offset_m + 1e-9:
                return _reject(f"local_offset_exceeds_limit:{off_norm:.3f}m>{self.max_local_offset_m:.3f}m")
            goal = np.asarray(est.xyz_m, dtype=np.float64) + off
            ok_b, err_b = self._check_target_bounds(goal)
            if not ok_b:
                return _reject(err_b)
            if cmd.arm in self.arms:
                start = np.asarray(self.arms[cmd.arm].tcp_xyz, dtype=np.float64)
                ok_c, err_c = self._check_swept_clearance(cmd.arm, start, goal)
                if not ok_c:
                    return _reject(err_c)
            target_xyz = (float(goal[0]), float(goal[1]), float(goal[2]))

        elif cmd.action == "move_path":
            if not cmd.target_ref_id:
                return _reject("missing_target_ref_id")
            est, err = self.verify_estimate(cmd.target_ref_id)
            if est is None or est.xyz_m is None:
                return _reject(err)
            if not cmd.waypoints_offsets:
                return _reject("empty_waypoints_offsets")
            if len(cmd.waypoints_offsets) > 400:
                return _reject(f"too_many_waypoints:{len(cmd.waypoints_offsets)}>400")
            anchor = np.asarray(est.xyz_m, dtype=np.float64)
            prev_pt = (
                np.asarray(self.arms[cmd.arm].tcp_xyz, dtype=np.float64)
                if cmd.arm in self.arms
                else None
            )
            for idx_wp, raw_off in enumerate(cmd.waypoints_offsets):
                off = np.asarray(raw_off, dtype=np.float64)
                off_norm = float(np.linalg.norm(off))
                if off_norm > self.max_local_offset_m + 1e-9:
                    return _reject(
                        f"waypoint_{idx_wp}_offset_exceeds_limit:{off_norm:.3f}m>{self.max_local_offset_m:.3f}m"
                    )
                goal = anchor + off
                ok_b, err_b = self._check_target_bounds(goal)
                if not ok_b:
                    return _reject(f"waypoint_{idx_wp}:{err_b}")
                if prev_pt is not None:
                    ok_c, err_c = self._check_swept_clearance(cmd.arm, prev_pt, goal)
                    if not ok_c:
                        return _reject(f"waypoint_{idx_wp}:{err_c}")
                prev_pt = goal
            target_xyz = (float(anchor[0]), float(anchor[1]), float(anchor[2]))

        elif cmd.action == "move_relative":
            if cmd.arm not in self.arms:
                return _reject("no_observed_arm_state_call_capture_first")
            off = np.asarray(cmd.local_offset_m, dtype=np.float64)
            off_norm = float(np.linalg.norm(off))
            if off_norm > self.max_local_offset_m + 1e-9:
                return _reject(f"relative_move_exceeds_limit:{off_norm:.3f}m>{self.max_local_offset_m:.3f}m")
            start = np.asarray(self.arms[cmd.arm].tcp_xyz, dtype=np.float64)
            goal = start + off
            ok_b, err_b = self._check_target_bounds(goal)
            if not ok_b:
                return _reject(err_b)
            ok_c, err_c = self._check_swept_clearance(cmd.arm, start, goal)
            if not ok_c:
                return _reject(err_c)
            target_xyz = (float(goal[0]), float(goal[1]), float(goal[2]))

        elif cmd.action in ("gripper", "home"):
            if not self.arms and self.state_version == 0:
                return _reject("no_initial_capture_yet")
        else:
            return _reject(f"unknown_action:{cmd.action}")

        # 4. Dispatch to backend executor
        try:
            status, reason, telemetry, updated_arms = executor(cmd, target_xyz)
        except Exception as exc:
            status = ReceiptStatus.OUTCOME_UNKNOWN
            reason = f"executor_exception:{type(exc).__name__}:{exc}"
            telemetry = {}
            updated_arms = None

        # 5. Update shared dual-arm state_version & HOLD latch (dry_run never mutates state!)
        if not cmd.dry_run:
            if status == ReceiptStatus.COMPLETED:
                self.state_version += 1
                if updated_arms is not None:
                    self.arms = dict(updated_arms)
            elif status in (ReceiptStatus.PROTECTIVE_STOP, ReceiptStatus.OUTCOME_UNKNOWN):
                self.state_version += 1
                self.hold_active = True
                self.hold_reason = f"{status.value}:{reason}"
                if updated_arms is not None:
                    self.arms = dict(updated_arms)

        rec = CommandReceipt(
            command_id=cmd.command_id,
            status=status,
            state_version_before=v_before,
            state_version_after=self.state_version,
            hold_active=self.hold_active,
            reason=reason,
            dry_run=bool(cmd.dry_run),
            telemetry=telemetry,
        )
        if not cmd.dry_run:
            self._receipts[cmd.command_id] = rec
        return rec

    def sync_post_batch_state(
        self,
        status: ReceiptStatus,
        reason: str,
        updated_arms: dict[ArmId, ArmSnapshot] | None,
        *,
        moved: bool = False,
    ) -> None:
        """Reconcile dual-arm state & HOLD latch after a backend flushes a batched command turn."""
        if updated_arms is not None:
            self.arms = dict(updated_arms)
        if status in (ReceiptStatus.PROTECTIVE_STOP, ReceiptStatus.OUTCOME_UNKNOWN):
            self.state_version += 1
            self.hold_active = True
            self.hold_reason = f"{status.value}:{reason}"
        elif status == ReceiptStatus.REJECTED and moved:
            # A waypoint can fail after earlier motion in the same batch.
            self.state_version += 1
