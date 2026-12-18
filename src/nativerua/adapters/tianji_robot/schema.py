"""Core immutable data contracts for Native-RUA pure-RGB bimanual observation, 3D geometry, and gated motion.

Aligned with Native-RUA (pure RGB, zero external segmenters, zero depth sensors):
  - `SceneRef`: cryptographically hashed multi-view RGB snapshot bound to `state_version` & `calib_rev`.
  - `PixelSighting`: calibrated 2D pixel keypoint identified by the VLM on a coordinate-gridded RGB view.
  - `SupportPlane`: host-signed SVD-fitted support plane `(normal, offset_h0)` (Appendix D.2).
  - `PointEstimate`: host-signed metric 3D anchor from multi-view ray triangulation or support-plane projection,
    carrying geometric validity gates (`residual_px`, `baseline_deg`, `skew_gap_mm`, `mm_per_px`).
  - `MotionCommand` & `CommandReceipt`: idempotent bimanual commands with `dry_run` reachability pre-check,
    `contact_expected` guarded probing, and 4-state receipt (`completed`, `rejected`, `protective_stop`, `outcome_unknown`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
from typing import Any, Literal

CameraId = Literal["head", "left_wrist", "right_wrist"]
ArmId = Literal["left", "right"]


class ReceiptStatus(str, Enum):
    COMPLETED = "completed"
    REJECTED = "rejected"
    PROTECTIVE_STOP = "protective_stop"
    OUTCOME_UNKNOWN = "outcome_unknown"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class CameraCalibration:
    camera_id: str
    width: int
    height: int
    K: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
    dist_coeffs: tuple[float, ...]
    T_base_cam: tuple[
        tuple[float, float, float, float],
        tuple[float, float, float, float],
        tuple[float, float, float, float],
        tuple[float, float, float, float],
    ]
    calib_rev: str
    captured_at_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "width": int(self.width),
            "height": int(self.height),
            "K": [list(r) for r in self.K],
            "dist_coeffs": list(self.dist_coeffs),
            "T_base_cam": [list(r) for r in self.T_base_cam],
            "calib_rev": self.calib_rev,
            "captured_at_s": float(self.captured_at_s),
        }


@dataclass(frozen=True)
class ArmSnapshot:
    arm: ArmId
    joints_deg: tuple[float, ...]
    tcp_xyz: tuple[float, float, float]
    tcp_rpy_deg: tuple[float, float, float] | None = (180.0, 0.0, 0.0)
    gripper_width_m: float = 0.08
    holding: bool = False
    joint_torque_nm: tuple[float, ...] = ()
    link_points_base: tuple[tuple[float, float, float], ...] = ()

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "tcp_xyz": [round(v, 4) for v in self.tcp_xyz],
            "tcp_rpy_deg": [round(v, 1) for v in self.tcp_rpy_deg] if self.tcp_rpy_deg is not None else None,
            "gripper_width_m": round(float(self.gripper_width_m), 4),
            "holding": bool(self.holding),
            "joints_deg": [round(v, 2) for v in self.joints_deg],
        }


@dataclass(frozen=True)
class SceneRef:
    scene_id: str
    state_version: int
    calib_rev: str
    captured_at_s: float
    cameras: tuple[str, ...]
    frame_hashes: dict[str, str]
    camera_timestamps_s: dict[str, float]
    arms: dict[ArmId, ArmSnapshot]
    host_sig: str = ""

    def summary(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "state_version": self.state_version,
            "calib_rev": self.calib_rev,
            "cameras": list(self.cameras),
            "modality": "rgb",
            "arms": {k: v.to_public_dict() for k, v in self.arms.items()},
        }


@dataclass(frozen=True)
class PixelSighting:
    camera_id: str
    uv: tuple[float, float]
    landmark_tag: str = "landmark"
    confidence: float = 1.0


@dataclass(frozen=True)
class SupportPlane:
    plane_id: str
    scene_id: str
    state_version: int
    calib_rev: str
    normal: tuple[float, float, float]
    offset_h0: float
    rms_error_m: float
    num_points: int
    quality_ok: bool = True
    reject_reason: str = ""
    host_sig: str = ""

    def z_at(self, x: float, y: float) -> float:
        nx, ny, nz = self.normal
        if abs(nz) < 1e-8:
            raise ValueError("Vertical plane has undefined z_at(x, y)")
        return (self.offset_h0 - nx * float(x) - ny * float(y)) / nz

    def summary(self) -> dict[str, Any]:
        return {
            "plane_id": self.plane_id,
            "normal": [round(v, 5) for v in self.normal],
            "offset_h0": round(float(self.offset_h0), 5),
            "rms_error_mm": round(float(self.rms_error_m) * 1000.0, 3),
            "num_points": int(self.num_points),
            "quality_ok": bool(self.quality_ok),
            "reject_reason": self.reject_reason,
        }


@dataclass(frozen=True)
class PointEstimate:
    estimate_id: str
    scene_id: str
    state_version: int
    calib_rev: str
    method: Literal["triangulate", "plane_intersect"]
    xyz_m: tuple[float, float, float] | None
    residual_px: float | None = None
    baseline_deg: float | None = None
    skew_gap_mm: float | None = None
    mm_per_px: float | None = None
    yaw_deg: float | None = None
    support_views: tuple[str, ...] = ()
    quality_ok: bool = False
    reject_reason: str = ""
    host_sig: str = ""

    @property
    def xyz(self) -> tuple[float, float, float] | None:
        return self.xyz_m

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "estimate_id": self.estimate_id,
            "scene_id": self.scene_id,
            "method": self.method,
            "quality_ok": bool(self.quality_ok),
            "support_views": list(self.support_views),
        }
        if self.xyz_m is not None:
            out["xyz_m"] = [round(v, 4) for v in self.xyz_m]
        if self.residual_px is not None:
            out["residual_px"] = round(float(self.residual_px), 3)
        if self.baseline_deg is not None:
            out["baseline_deg"] = round(float(self.baseline_deg), 2)
        if self.skew_gap_mm is not None:
            out["skew_gap_mm"] = round(float(self.skew_gap_mm), 2)
        if self.mm_per_px is not None:
            out["mm_per_px"] = round(float(self.mm_per_px), 3)
        if self.yaw_deg is not None:
            out["yaw_deg"] = round(float(self.yaw_deg), 2)
        if self.reject_reason:
            out["reject_reason"] = self.reject_reason
        return out


@dataclass(frozen=True)
class MotionCommand:
    command_id: str
    arm: ArmId
    action: Literal["move_to_estimate", "move_path", "move_relative", "gripper", "home"]
    target_ref_id: str | None = None
    local_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    waypoints_offsets: tuple[tuple[float, float, float], ...] = ()
    path_mode: str = "line"
    rpy_deg: tuple[float, float, float] | None = None
    gripper_opening: float | str | None = None
    speed_scale: float = 0.5
    max_delta_torque_nm: float = 5.0
    dry_run: bool = False
    contact_expected: bool = False


@dataclass(frozen=True)
class CommandReceipt:
    command_id: str
    status: ReceiptStatus
    state_version_before: int
    state_version_after: int
    hold_active: bool
    reason: str = ""
    deduplicated: bool = False
    dry_run: bool = False
    telemetry: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "command_id": self.command_id,
            "status": self.status.value,
            "state_version_before": self.state_version_before,
            "state_version_after": self.state_version_after,
            "hold_active": bool(self.hold_active),
            "reason": self.reason,
            "deduplicated": bool(self.deduplicated),
            "dry_run": bool(self.dry_run),
            "telemetry": self.telemetry,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)
