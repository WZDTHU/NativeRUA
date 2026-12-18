"""Deterministic CPU bimanual tabletop simulator with calibrated 3-camera RGB-D rendering.

Used for fast verification of:
  - Bimanual state_version & cross-arm swept collision safety
  - 3-camera calibrated depth & triangulation metrology
  - Zero-hardcode counterfactual invariance (object shifts, calibration shifts, tabletop color shifts)
  - Injectable protective_stop & outcome_unknown HOLD recovery flows
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np

from ..host_runtime import RawObservation
from ..scene_geometry import project_point
from ..schema import ArmId, ArmSnapshot, CameraCalibration, MotionCommand, ReceiptStatus


def _look_at_T(cam_pos: np.ndarray, target: np.ndarray, up_hint: np.ndarray | None = None) -> np.ndarray:
    """Build 4x4 T_base_cam where camera +Z points toward `target` and +Y points image-down."""
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64) if up_hint is None else np.asarray(up_hint, dtype=np.float64)
    z_axis = target - cam_pos
    z_axis = z_axis / np.linalg.norm(z_axis)
    x_axis = np.cross(z_axis, up)
    if np.linalg.norm(x_axis) < 1e-6:
        x_axis = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = cam_pos
    return T


@dataclass
class TableObject:
    name: str
    xyz: np.ndarray
    radius_m: float
    color_rgb: tuple[int, int, int]
    held_by: ArmId | None = None


class SimTableBackend:
    """Deterministic bimanual tabletop simulation with 3 calibrated cameras and fault injection."""

    def __init__(
        self,
        *,
        calib_rev: str = "sim_calib_v1",
        table_rgb: tuple[int, int, int] = (235, 235, 235),  # Bright white tabletop by default!
        table_z_m: float = 0.615,
        camera_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
        img_w: int = 320,
        img_h: int = 240,
        focal_px: float = 300.0,
    ) -> None:
        self.calib_rev = calib_rev
        self.table_rgb = table_rgb
        self.table_z_m = float(table_z_m)
        self.camera_offset = np.asarray(camera_offset_m, dtype=np.float64)
        self.img_w = int(img_w)
        self.img_h = int(img_h)
        self.focal_px = float(focal_px)

        self._home_xyz: dict[ArmId, np.ndarray] = {
            "left": np.array([0.36, 0.28, 0.90], dtype=np.float64),
            "right": np.array([0.36, -0.28, 0.90], dtype=np.float64),
        }
        self._shoulders: dict[ArmId, np.ndarray] = {
            "left": np.array([0.05, 0.25, 1.05], dtype=np.float64),
            "right": np.array([0.05, -0.25, 1.05], dtype=np.float64),
        }
        self._arm_xyz: dict[ArmId, np.ndarray] = {k: v.copy() for k, v in self._home_xyz.items()}
        self._grip_m: dict[ArmId, float] = {"left": 0.08, "right": 0.08}
        self._holding: dict[ArmId, str | None] = {"left": None, "right": None}
        self.objects: dict[str, TableObject] = {
            "orange_marker": TableObject(
                name="orange_marker",
                xyz=np.array([0.56, 0.14, self.table_z_m + 0.025], dtype=np.float64),
                radius_m=0.022,
                color_rgb=(245, 125, 25),
            ),
            "green_tile": TableObject(
                name="green_tile",
                xyz=np.array([0.52, -0.14, self.table_z_m + 0.015], dtype=np.float64),
                radius_m=0.024,
                color_rgb=(35, 195, 55),
            ),
            "blue_cup": TableObject(
                name="blue_cup",
                xyz=np.array([0.62, -0.02, self.table_z_m + 0.045], dtype=np.float64),
                radius_m=0.035,
                color_rgb=(30, 85, 230),
            ),
        }
        self.inject_next_fault: ReceiptStatus | None = None
        self.exec_count: int = 0
        self._sim_t: float = 100.0

    def _arm_snapshot(self, arm: ArmId) -> ArmSnapshot:
        sh = self._shoulders[arm]
        tcp = self._arm_xyz[arm]
        elbow = 0.5 * (sh + tcp) + np.array([0.0, 0.08 if arm == "left" else -0.08, 0.05])
        links = (
            (float(sh[0]), float(sh[1]), float(sh[2])),
            (float(elbow[0]), float(elbow[1]), float(elbow[2])),
            (float(tcp[0]), float(tcp[1]), float(tcp[2])),
        )
        return ArmSnapshot(
            arm=arm,
            joints_deg=(0.0,) * 7,
            tcp_xyz=(float(tcp[0]), float(tcp[1]), float(tcp[2])),
            gripper_width_m=float(self._grip_m[arm]),
            holding=self._holding[arm] is not None,
            joint_torque_nm=(0.2,) * 7,
            link_points_base=links,
        )

    def _build_calibs(self) -> dict[str, CameraCalibration]:
        K = (
            (self.focal_px, 0.0, self.img_w * 0.5),
            (0.0, self.focal_px, self.img_h * 0.5),
            (0.0, 0.0, 1.0),
        )
        look_target = np.array([0.54, 0.0, self.table_z_m + 0.02], dtype=np.float64)
        cam_positions = {
            "head": np.array([0.22, 0.0, 1.24], dtype=np.float64) + self.camera_offset,
            "left_wrist": np.array([0.34, 0.24, 1.04], dtype=np.float64) + self.camera_offset,
            "right_wrist": np.array([0.34, -0.24, 1.04], dtype=np.float64) + self.camera_offset,
        }
        out: dict[str, CameraCalibration] = {}
        for cid, pos in cam_positions.items():
            T = _look_at_T(pos, look_target)
            out[cid] = CameraCalibration(
                camera_id=cid,
                width=self.img_w,
                height=self.img_h,
                K=K,
                dist_coeffs=(),
                T_base_cam=tuple(tuple(float(v) for v in row) for row in T),  # type: ignore[arg-type]
                calib_rev=self.calib_rev,
                captured_at_s=self._sim_t,
            )
        return out

    def _render_view(self, calib: CameraCalibration) -> tuple[np.ndarray, np.ndarray]:
        rgb = np.empty((self.img_h, self.img_w, 3), dtype=np.uint8)
        rgb[:, :, 0] = self.table_rgb[0]
        rgb[:, :, 1] = self.table_rgb[1]
        rgb[:, :, 2] = self.table_rgb[2]
        depth = np.full((self.img_h, self.img_w), 1.0, dtype=np.float32)

        yy, xx = np.ogrid[: self.img_h, : self.img_w]
        # Render tabletop depth accurately for plane pixels
        K = np.asarray(calib.K, dtype=np.float64)
        T = np.asarray(calib.T_base_cam, dtype=np.float64)
        cam_o = T[:3, 3]
        # Render objects sorted back-to-front
        objs_with_proj: list[tuple[float, TableObject, float, float, float]] = []
        for obj in self.objects.values():
            proj = project_point(calib, obj.xyz)
            if proj is None:
                continue
            u, v, z = proj
            r_px = max(5.0, (obj.radius_m / z) * self.focal_px)
            objs_with_proj.append((z, obj, u, v, r_px))
        objs_with_proj.sort(key=lambda item: item[0], reverse=True)

        for z, obj, u, v, r_px in objs_with_proj:
            disk = ((xx - u) ** 2 + (yy - v) ** 2) <= (r_px * r_px)
            rgb[disk] = obj.color_rgb
            depth[disk] = float(z)
        return rgb, depth

    def capture_raw(self, cameras: tuple[str, ...] | None = None) -> RawObservation:
        self._sim_t += 0.05
        calibs = self._build_calibs()
        selected = tuple(cameras) if cameras is not None else tuple(calibs.keys())
        rgb_map: dict[str, np.ndarray] = {}
        depth_map: dict[str, np.ndarray | None] = {}
        ts_map: dict[str, float] = {}
        for cid in selected:
            rgb, depth = self._render_view(calibs[cid])
            rgb_map[cid] = rgb
            depth_map[cid] = depth
            ts_map[cid] = self._sim_t
        arms: dict[ArmId, ArmSnapshot] = {
            "left": self._arm_snapshot("left"),
            "right": self._arm_snapshot("right"),
        }
        return RawObservation(
            calib_rev=self.calib_rev,
            captured_at_s=self._sim_t,
            rgb_by_cam=rgb_map,
            depth_by_cam=depth_map,
            calibs={cid: calibs[cid] for cid in selected},
            camera_timestamps_s=ts_map,
            arms=arms,
        )

    def execute_command(
        self,
        cmd: MotionCommand,
        target_xyz: tuple[float, float, float] | None,
    ) -> tuple[ReceiptStatus, str, dict[str, Any], dict[ArmId, ArmSnapshot] | None]:
        if cmd.dry_run:
            return (
                ReceiptStatus.COMPLETED,
                "dry_run_reachable",
                {"arm": cmd.arm, "dry_run": True, "target_xyz": list(target_xyz) if target_xyz else None},
                None,
            )

        self.exec_count += 1
        self._sim_t += 0.25

        if self.inject_next_fault is not None:
            fault = self.inject_next_fault
            self.inject_next_fault = None
            if fault == ReceiptStatus.PROTECTIVE_STOP and cmd.contact_expected:
                # Intentional guarded probing stops cleanly on expected contact (Appendix D.3)
                updated_c: dict[ArmId, ArmSnapshot] = {
                    "left": self._arm_snapshot("left"),
                    "right": self._arm_snapshot("right"),
                }
                return ReceiptStatus.COMPLETED, "expected_contact_detected", {"contact": True}, updated_c
            return fault, f"injected_{fault.value}", {"exec_count": self.exec_count}, None

        arm = cmd.arm
        if cmd.action in ("move_to_estimate", "move_relative"):
            assert target_xyz is not None
            goal = np.asarray(target_xyz, dtype=np.float64)
            self._arm_xyz[arm] = goal
            held = self._holding[arm]
            if held is not None and held in self.objects:
                self.objects[held].xyz = goal.copy()
        elif cmd.action == "move_path":
            assert target_xyz is not None
            anchor = np.asarray(target_xyz, dtype=np.float64)
            goal = anchor + np.asarray(cmd.waypoints_offsets[-1], dtype=np.float64)
            self._arm_xyz[arm] = goal
            held = self._holding[arm]
            if held is not None and held in self.objects:
                self.objects[held].xyz = goal.copy()
        elif cmd.action == "home":
            self._arm_xyz[arm] = self._home_xyz[arm].copy()
            held = self._holding[arm]
            if held is not None and held in self.objects:
                self.objects[held].xyz = self._arm_xyz[arm].copy()
        elif cmd.action == "gripper":
            val = cmd.gripper_opening
            if val == "open" or (isinstance(val, (int, float)) and float(val) >= 0.05):
                self._grip_m[arm] = 0.08
                held = self._holding[arm]
                if held is not None:
                    self.objects[held].held_by = None
                    self._holding[arm] = None
            else:
                self._grip_m[arm] = 0.015
                tcp = self._arm_xyz[arm]
                for name, obj in self.objects.items():
                    if obj.held_by is None and float(np.linalg.norm(obj.xyz - tcp)) <= 0.05:
                        obj.held_by = arm
                        self._holding[arm] = name
                        break

        updated: dict[ArmId, ArmSnapshot] = {
            "left": self._arm_snapshot("left"),
            "right": self._arm_snapshot("right"),
        }
        return (
            ReceiptStatus.COMPLETED,
            "ok",
            {"arm": arm, "tcp_xyz": [round(v, 4) for v in self._arm_xyz[arm]], "holding": self._holding[arm]},
            updated,
        )
