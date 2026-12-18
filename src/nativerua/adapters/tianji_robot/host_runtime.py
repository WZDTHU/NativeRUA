"""Unified Native-RUA pure-RGB bimanual host runtime (ZERO external segmenters, ZERO depth maps).

Implements Native-RUA's calibrated robot primitive groups P_gen (Section 3.1–3.2, Appendix C–D):
  1. View & state readout (0 physics steps): calibrated multi-view RGB + 80px/40px coordinate grids,
     active `crop_zoom` (preserving original full-frame `(u, v)` indices), `epipolar_guide`,
     `project_check`, and raw read-only `image()` readout.
  2. Calibrated 3D geometry (0 physics steps): closed-form multi-view ray `triangulate()` (Eq. 1/8)
     with parallax / cheirality / reprojection validity gates, SVD `fit_plane()` (Appendix D.2),
     `plane_point()` (Eq. 8), and local spatial-moment refinement `refine_local_moment()` (Eq. 5).
  3. Guarded bimanual motion control: object-relative `move()` (Eq. 2) with `dry_run` reachability
     pre-checks, `contact_expected` probing, idempotent `command_id`, cross-arm swept clearance,
     and `HOLD` latch on `protective_stop` / `outcome_unknown`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence

import numpy as np

from .active_vision import (
    encode_png,
    render_crop_zoom,
    render_epipolar_guide,
    render_reprojection_check,
    render_visual_grid_png,
)
from .command_gate import CommandGate
from .scene_geometry import (
    fit_support_plane,
    project_arm_self_mask,
    ray_plane_intersect,
    refine_local_moment as compute_local_moment,
    triangulate as compute_triangulate,
)
from .schema import (
    ArmId,
    ArmSnapshot,
    CameraCalibration,
    CommandReceipt,
    MotionCommand,
    PixelSighting,
    PointEstimate,
    ReceiptStatus,
    SceneRef,
    SupportPlane,
    sha256_bytes,
)


@dataclass
class RawObservation:
    calib_rev: str
    captured_at_s: float
    rgb_by_cam: dict[str, np.ndarray]
    calibs: dict[str, CameraCalibration]
    camera_timestamps_s: dict[str, float]
    arms: dict[ArmId, ArmSnapshot]
    depth_by_cam: dict[str, np.ndarray | None] | None = None  # Unused in pure-RGB Native-RUA
    has_visual_grid: bool = False
    task_artifacts: dict[str, Any] | None = None


class RobotBackend(Protocol):
    def capture_raw(self, cameras: tuple[str, ...] | None = None) -> RawObservation: ...

    def execute_command(
        self,
        cmd: MotionCommand,
        target_xyz: tuple[float, float, float] | None,
    ) -> tuple[ReceiptStatus, str, dict[str, Any], dict[ArmId, ArmSnapshot] | None]: ...


class BimanualHostRuntime:
    """Native-RUA pure-RGB host authority (zero external neural detectors or segmenters)."""

    def __init__(
        self,
        backend: RobotBackend,
        *,
        gate: CommandGate | None = None,
        use_visual_grid: bool = True,
        use_arm_self_mask: bool = True,
    ) -> None:
        self.backend = backend
        self.gate = gate or CommandGate()
        self.use_visual_grid = bool(use_visual_grid)
        self.use_arm_self_mask = bool(use_arm_self_mask)

        self._scene_obs: dict[str, RawObservation] = {}
        self._scene_pngs: dict[str, dict[str, bytes]] = {}
        self._scene_grid_pngs: dict[str, dict[str, bytes]] = {}
        self._pending_visual_attachments: dict[str, bytes] = {}
        self._latest_scene: SceneRef | None = None
        self._task_artifacts: dict[str, Any] = {}
        self._cmd_seq: int = 0

    def task_artifacts(self) -> dict[str, Any]:
        """Return read-only task-supplied public artifacts (e.g. immutable target STROKES)."""
        if not self._task_artifacts and hasattr(self.backend, "task_artifacts"):
            raw_art = self.backend.task_artifacts()
            if isinstance(raw_art, dict):
                self._task_artifacts.update(raw_art)
        return dict(self._task_artifacts)

    def begin_turn(self) -> None:
        if hasattr(self.backend, "begin_turn"):
            self.backend.begin_turn()

    def flush_turn(self) -> CommandReceipt | None:
        if not hasattr(self.backend, "flush_turn"):
            return None
        res = self.backend.flush_turn()
        if res is None:
            return None
        status, reason, telemetry, updated_arms = res
        v_before = self.gate.state_version
        self.gate.sync_post_batch_state(
            status, reason, updated_arms, moved=bool((telemetry.get("batch") or {}).get("moved"))
        )
        return CommandReceipt(
            command_id=self._auto_cmd_id("batch", None),
            status=status,
            state_version_before=v_before,
            state_version_after=self.gate.state_version,
            hold_active=self.gate.hold_active,
            reason=reason,
            telemetry=telemetry,
        )

    @property
    def latest_scene(self) -> SceneRef | None:
        return self._latest_scene

    def latest_camera_pngs(self, *, raw: bool = False) -> dict[str, bytes]:
        if self._latest_scene is None:
            return {}
        sid = self._latest_scene.scene_id
        if not raw and self.use_visual_grid and sid in self._scene_grid_pngs:
            return dict(self._scene_grid_pngs[sid])
        return dict(self._scene_pngs.get(sid) or {})

    def consume_visual_attachments(self) -> dict[str, bytes]:
        """Return and clear any active-vision images (crop_zoom / epipolar_guide / project_check)."""
        out = dict(self._pending_visual_attachments)
        self._pending_visual_attachments.clear()
        return out

    def capture(self, *, cameras: tuple[str, ...] | None = None) -> SceneRef:
        if hasattr(self.backend, "has_pending_turn") and self.backend.has_pending_turn():
            self.flush_turn()
        raw = self.backend.capture_raw(cameras=cameras)
        if raw.task_artifacts:
            self._task_artifacts.update(raw.task_artifacts)
        cam_ids = tuple(sorted(raw.rgb_by_cam.keys()))
        pngs: dict[str, bytes] = {}
        grid_pngs: dict[str, bytes] = {}
        hashes: dict[str, str] = {}
        for cid in cam_ids:
            png = encode_png(raw.rgb_by_cam[cid])
            pngs[cid] = png
            if self.use_visual_grid:
                grid_pngs[cid] = png if raw.has_visual_grid else render_visual_grid_png(raw.rgb_by_cam[cid])
            hashes[cid] = sha256_bytes(png)

        scene_id = self.gate._next_id("scene")
        unsigned = SceneRef(
            scene_id=scene_id,
            state_version=self.gate.state_version + 1,
            calib_rev=raw.calib_rev,
            captured_at_s=float(raw.captured_at_s),
            cameras=cam_ids,
            frame_hashes=hashes,
            camera_timestamps_s=dict(raw.camera_timestamps_s),
            arms=dict(raw.arms),
        )
        signed = self.gate.register_scene(unsigned)
        self._scene_obs[signed.scene_id] = raw
        self._scene_pngs[signed.scene_id] = pngs
        if grid_pngs:
            self._scene_grid_pngs[signed.scene_id] = grid_pngs
        self._latest_scene = signed
        return signed

    def _require_valid_scene(self, scene: SceneRef) -> RawObservation:
        ok, err = self.gate.verify_scene(scene)
        if not ok:
            raise RuntimeError(f"invalid_scene_handle:{err}")
        obs = self._scene_obs.get(scene.scene_id)
        if obs is None:
            raise RuntimeError(f"scene_data_unavailable:{scene.scene_id}")
        return obs

    def image(self, scene: SceneRef, camera: str) -> np.ndarray:
        """Read-only RGB numpy array (H, W, 3) uint8 for local spatial-moment inspection."""
        obs = self._require_valid_scene(scene)
        if camera not in obs.rgb_by_cam:
            raise RuntimeError(f"unknown_camera:{camera}")
        arr = obs.rgb_by_cam[camera].copy()
        arr.setflags(write=False)
        return arr

    def crop_zoom(
        self,
        scene: SceneRef,
        camera: str,
        *,
        box_xyxy: Sequence[float] | None = None,
        center_uv: Sequence[float] | None = None,
        radius_px: int = 80,
    ) -> dict[str, Any]:
        """Active Zoom-in crop from raw RGB; grid labels strictly preserve ORIGINAL full-image `(u, v)`."""
        obs = self._require_valid_scene(scene)
        if camera not in obs.rgb_by_cam:
            raise RuntimeError(f"unknown_camera:{camera}")
        png, meta = render_crop_zoom(
            obs.rgb_by_cam[camera],
            box_xyxy=box_xyxy,
            center_uv=center_uv,
            radius_px=radius_px,
        )
        x0, y0, x1, y1 = meta["orig_box_xyxy"]
        tag = f"zoom_{camera}_{x0}_{y0}_{x1}_{y1}"
        if len(self._pending_visual_attachments) < 6:
            self._pending_visual_attachments[tag] = png
        meta["camera"] = camera
        meta["image_label"] = tag
        return meta

    def epipolar_guide(
        self,
        scene: SceneRef,
        src_camera: str,
        src_uv: Sequence[float],
        *,
        dst_cameras: Sequence[str] | None = None,
        zoom_crop: bool = True,
    ) -> dict[str, Any]:
        """Project calibrated Brown-Conrady epipolar ray from `(src_camera, src_uv)` onto target cameras."""
        obs = self._require_valid_scene(scene)
        if src_camera not in obs.calibs:
            raise RuntimeError(f"unknown_camera:{src_camera}")
        uv = (float(src_uv[0]), float(src_uv[1]))
        targets = (
            tuple(dst_cameras)
            if dst_cameras is not None
            else tuple(c for c in sorted(obs.calibs.keys()) if c != src_camera)
        )
        results: dict[str, Any] = {}
        for dst in targets:
            if dst == src_camera or dst not in obs.calibs or dst not in obs.rgb_by_cam:
                continue
            png, meta = render_epipolar_guide(
                obs.calibs[src_camera],
                uv,
                obs.calibs[dst],
                obs.rgb_by_cam[dst],
                zoom_crop=zoom_crop,
            )
            tag = f"epipolar_{src_camera}_{int(round(uv[0]))}_{int(round(uv[1]))}_to_{dst}"
            if meta.get("visible") and len(self._pending_visual_attachments) < 6:
                self._pending_visual_attachments[tag] = png
                meta["image_label"] = tag
            results[dst] = meta
        return results

    def project_check(
        self,
        scene: SceneRef,
        estimate: PointEstimate,
        *,
        cameras: Sequence[str] | None = None,
        label: str = "",
    ) -> dict[str, Any]:
        """Project a host-signed 3D PointEstimate onto camera views for 2D reprojection verification."""
        obs = self._require_valid_scene(scene)
        est, err = self.gate.verify_estimate(estimate)
        if est is None or est.xyz_m is None:
            raise RuntimeError(f"invalid_estimate:{err}")
        targets = tuple(cameras) if cameras is not None else tuple(sorted(obs.calibs.keys()))
        results: dict[str, Any] = {}
        for cid in targets:
            if cid not in obs.calibs or cid not in obs.rgb_by_cam:
                continue
            png, meta = render_reprojection_check(
                obs.calibs[cid],
                obs.rgb_by_cam[cid],
                est.xyz_m,
                label=label or est.estimate_id,
            )
            tag = f"check_{est.estimate_id}_{cid}"
            if meta.get("visible") and len(self._pending_visual_attachments) < 6:
                self._pending_visual_attachments[tag] = png
                meta["image_label"] = tag
            results[cid] = meta
        return results

    def refine_local_moment(
        self,
        scene: SceneRef,
        camera: str,
        seed_uv: Sequence[float],
        *,
        radius_px: int = 24,
    ) -> dict[str, Any]:
        """Local spatial-moment centroid & principal grasp angle refinement (Appendix D.1 Eq. 5)."""
        obs = self._require_valid_scene(scene)
        if camera not in obs.rgb_by_cam:
            raise RuntimeError(f"unknown_camera:{camera}")
        res = compute_local_moment(
            obs.rgb_by_cam[camera],
            (float(seed_uv[0]), float(seed_uv[1])),
            radius_px=int(radius_px),
        )
        res["camera"] = camera
        return res

    def triangulate(
        self,
        scene: SceneRef,
        sightings: tuple[PixelSighting, ...],
        *,
        min_parallax_deg: float = 1.0,
        max_residual_px: float = 3.0,
    ) -> PointEstimate:
        obs = self._require_valid_scene(scene)
        occ_masks = None
        if self.use_arm_self_mask:
            occ_masks = {
                cid: project_arm_self_mask(cal, obs.arms)
                for cid, cal in obs.calibs.items()
            }
        est = compute_triangulate(
            scene,
            sightings,
            obs.calibs,
            estimate_id=self.gate._next_id("est"),
            min_parallax_deg=float(min_parallax_deg),
            max_residual_px=float(max_residual_px),
            third_view_occluded_masks=occ_masks,
        )
        return self.gate.register_estimate(est)

    def fit_plane(
        self,
        scene: SceneRef,
        estimates_or_points: Sequence[PointEstimate | Sequence[float]],
    ) -> SupportPlane:
        """Fit an SVD support plane `(n, h0)` from >= 3 host-verified 3D surface points (Appendix D.2)."""
        self._require_valid_scene(scene)
        pts: list[tuple[float, float, float]] = []
        for item in estimates_or_points:
            if isinstance(item, PointEstimate):
                est, err = self.gate.verify_estimate(item)
                if est is None or est.xyz_m is None:
                    raise RuntimeError(f"invalid_plane_point_estimate:{err}")
                pts.append(est.xyz_m)
            else:
                raise RuntimeError("zero_hardcode_violation:fit_plane_requires_host_signed_PointEstimates")
        plane = fit_support_plane(scene, pts, plane_id=self.gate._next_id("plane"))
        return self.gate.register_plane(plane)

    def plane_point(
        self,
        scene: SceneRef,
        camera: str,
        uv: tuple[float, float],
        plane_or_z: float | SupportPlane,
    ) -> PointEstimate:
        obs = self._require_valid_scene(scene)
        if camera not in obs.calibs:
            raise RuntimeError(f"unknown_camera:{camera}")
        if isinstance(plane_or_z, SupportPlane):
            ok, err = self.gate.verify_plane(plane_or_z)
            if not ok:
                raise RuntimeError(f"invalid_support_plane:{err}")
        est = ray_plane_intersect(
            scene,
            obs.calibs[camera],
            uv,
            plane_or_z,
            estimate_id=self.gate._next_id("est"),
        )
        return self.gate.register_estimate(est)

    def _auto_cmd_id(self, prefix: str, command_id: str | None) -> str:
        if command_id:
            return str(command_id)
        self._cmd_seq += 1
        return f"{prefix}_{self.gate.state_version}_{self._cmd_seq:04d}"

    def move(
        self,
        *,
        arm: ArmId,
        target: PointEstimate,
        offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rpy_deg: tuple[float, float, float] | None = None,
        path: str = "line",
        command_id: str | None = None,
        speed: float = 0.5,
        max_delta_torque_nm: float = 5.0,
        dry_run: bool = False,
        contact_expected: bool = False,
    ) -> CommandReceipt:
        est, err = self.gate.verify_estimate(target)
        cid = self._auto_cmd_id("move", command_id)
        if est is None:
            if dry_run:
                return CommandReceipt(
                    command_id=cid,
                    status=ReceiptStatus.REJECTED,
                    state_version_before=self.gate.state_version,
                    state_version_after=self.gate.state_version,
                    hold_active=self.gate.hold_active,
                    reason=err,
                    dry_run=True,
                )
            return self.gate.record_rejection(cid, err)
        cmd = MotionCommand(
            command_id=cid,
            arm=arm,
            action="move_to_estimate",
            target_ref_id=est.estimate_id,
            local_offset_m=(float(offset[0]), float(offset[1]), float(offset[2])),
            path_mode=str(path),
            rpy_deg=rpy_deg,
            speed_scale=float(speed),
            max_delta_torque_nm=float(max_delta_torque_nm),
            dry_run=bool(dry_run),
            contact_expected=bool(contact_expected),
        )
        return self.gate.execute(cmd, self.backend.execute_command)

    def move_path(
        self,
        *,
        arm: ArmId,
        target: PointEstimate,
        offsets: Sequence[Sequence[float]],
        rpy_deg: tuple[float, float, float] | None = None,
        path: str = "line",
        command_id: str | None = None,
        speed: float = 0.5,
        max_delta_torque_nm: float = 5.0,
        dry_run: bool = False,
        contact_expected: bool = False,
    ) -> CommandReceipt:
        """Execute a host-gated sequence of object-relative waypoint offsets anchored at `target`."""
        est, err = self.gate.verify_estimate(target)
        cid = self._auto_cmd_id("path", command_id)
        if est is None:
            if dry_run:
                return CommandReceipt(
                    command_id=cid,
                    status=ReceiptStatus.REJECTED,
                    state_version_before=self.gate.state_version,
                    state_version_after=self.gate.state_version,
                    hold_active=self.gate.hold_active,
                    reason=err,
                    dry_run=True,
                )
            return self.gate.record_rejection(cid, err)
        wps = tuple((float(o[0]), float(o[1]), float(o[2])) for o in offsets)
        cmd = MotionCommand(
            command_id=cid,
            arm=arm,
            action="move_path",
            target_ref_id=est.estimate_id,
            waypoints_offsets=wps,
            path_mode=str(path),
            rpy_deg=rpy_deg,
            speed_scale=float(speed),
            max_delta_torque_nm=float(max_delta_torque_nm),
            dry_run=bool(dry_run),
            contact_expected=bool(contact_expected),
        )
        return self.gate.execute(cmd, self.backend.execute_command)

    def move_relative(
        self,
        *,
        arm: ArmId,
        delta: tuple[float, float, float],
        rpy_deg: tuple[float, float, float] | None = None,
        path: str = "line",
        command_id: str | None = None,
        speed: float = 0.5,
        max_delta_torque_nm: float = 5.0,
        dry_run: bool = False,
        contact_expected: bool = False,
    ) -> CommandReceipt:
        cmd = MotionCommand(
            command_id=self._auto_cmd_id("rel", command_id),
            arm=arm,
            action="move_relative",
            local_offset_m=(float(delta[0]), float(delta[1]), float(delta[2])),
            path_mode=str(path),
            rpy_deg=rpy_deg,
            speed_scale=float(speed),
            max_delta_torque_nm=float(max_delta_torque_nm),
            dry_run=bool(dry_run),
            contact_expected=bool(contact_expected),
        )
        return self.gate.execute(cmd, self.backend.execute_command)

    def grip(
        self,
        *,
        arm: ArmId,
        opening: float | str,
        command_id: str | None = None,
    ) -> CommandReceipt:
        cmd = MotionCommand(
            command_id=self._auto_cmd_id("grip", command_id),
            arm=arm,
            action="gripper",
            gripper_opening=opening,
        )
        return self.gate.execute(cmd, self.backend.execute_command)

    def home(self, *, arm: str = "both", command_id: str | None = None) -> list[CommandReceipt]:
        sides: tuple[ArmId, ...] = ("left", "right") if arm == "both" else (arm,)  # type: ignore[assignment]
        out: list[CommandReceipt] = []
        for s in sides:
            cid = f"{command_id}_{s}" if command_id else self._auto_cmd_id(f"home_{s}", None)
            cmd = MotionCommand(command_id=cid, arm=s, action="home")
            out.append(self.gate.execute(cmd, self.backend.execute_command))
        return out

    def public_state(self) -> dict[str, Any]:
        tips = getattr(self.backend, "last_tips", None) or {}
        arms_pub: dict[str, Any] = {}
        for k, v in self.gate.arms.items():
            d = v.to_public_dict()
            if k in tips:
                d["fingertip_xyz"] = [round(float(x), 5) for x in tips[k]]
            arms_pub[k] = d
        return {
            "state_version": self.gate.state_version,
            "calib_rev": self.gate.active_calib_rev,
            "hold_active": self.gate.hold_active,
            "hold_reason": self.gate.hold_reason,
            "arms": arms_pub,
        }

    def active_handles_summary(self) -> dict[str, Any]:
        """Return host-verified valid handles for bounded 32k context projection."""
        valid_ests = [
            e.summary()
            for e in self.gate._estimates.values()
            if e.quality_ok
            and e.calib_rev == self.gate.active_calib_rev
            and (self.gate.state_version - e.state_version) <= self.gate.max_stale_versions
        ]
        valid_planes = [
            p.summary()
            for p in self.gate._planes.values()
            if p.quality_ok and p.calib_rev == self.gate.active_calib_rev
        ]
        return {
            "state_version": self.gate.state_version,
            "calib_rev": self.gate.active_calib_rev,
            "hold_active": self.gate.hold_active,
            "valid_estimates": valid_ests[-6:],
            "valid_planes": valid_planes[-2:],
        }
