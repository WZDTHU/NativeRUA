"""Calibrated pure-RGB 3D geometry & local spatial-moment primitives for Native-RUA.

Implements Appendix D.1–D.2 of Native-RUA (zero depth maps, zero external neural segmenters):
  1. `pixel_to_ray` & `project_point`: Brown-Conrady bidirectional pinhole projection.
  2. `project_arm_self_mask`: analytical dual-arm kinematic visibility check (skipping own-wrist TCP gap).
  3. `refine_local_moment` (Eq. 5): local foreground-weighted centroid & principal axis angle psi around
     a VLM-pointed 2D keypoint `(u_hat, v_hat)` — zero scene-wide HSV color thresholds!
  4. `triangulate` (Eq. 1 & 8): closed-form multi-view ray triangulation with Native-RUA validity gates:
       - parallax sufficiency (`theta_min = 1.0 deg`)
       - positive cheirality (`z_cam > 0` across all views)
       - reprojection consistency (`<= tau_reproj = 3.0 px`)
       - diagnostic `skew_gap_mm` and `mm_per_px` pixel sensitivity.
  5. `fit_support_plane` (Appendix D.2): SVD support-plane calibration `(n, h0)` from >= 3 non-collinear
     triangulated surface points (`n_z > 0`), enabling zero-shot transfer to variable tabletop heights.
  6. `ray_plane_intersect` (Eq. 8): single-view ray intersection with a scalar Z plane or fitted `SupportPlane`.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from .schema import ArmSnapshot, CameraCalibration, PixelSighting, PointEstimate, SceneRef, SupportPlane


def _calib_mats(calib: CameraCalibration) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    K = np.asarray(calib.K, dtype=np.float64)
    coeffs = np.asarray(calib.dist_coeffs, dtype=np.float64)
    T = np.asarray(calib.T_base_cam, dtype=np.float64)
    return K, coeffs, T


def pixel_to_ray(calib: CameraCalibration, uv: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Back-project pixel `(u, v)` into `(origin_base, unit_dir_base)` with Brown-Conrady undistortion."""
    K, coeffs, T = _calib_mats(calib)
    u, v = float(uv[0]), float(uv[1])
    xd = (u - K[0, 2]) / K[0, 0]
    yd = (v - K[1, 2]) / K[1, 1]
    if len(coeffs) >= 5 and any(abs(float(c)) > 1e-12 for c in coeffs[:5]):
        k1, k2, p1, p2, k3 = coeffs[:5]
        x, y = xd, yd
        for _ in range(10):
            r2 = x * x + y * y
            rad = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
            dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
            dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
            x = (xd - dx) / rad
            y = (yd - dy) / rad
        d_cam = np.array([x, y, 1.0], dtype=np.float64)
    else:
        d_cam = np.array([xd, yd, 1.0], dtype=np.float64)
    d_cam /= np.linalg.norm(d_cam)
    origin = T[:3, 3].copy()
    direction = T[:3, :3] @ d_cam
    direction /= np.linalg.norm(direction)
    return origin, direction


def project_point(calib: CameraCalibration, xyz_base: Sequence[float]) -> tuple[float, float, float] | None:
    """Project a 3D base-frame point into `(u, v, z_cam)`; returns `None` if behind camera."""
    K, coeffs, T = _calib_mats(calib)
    p_w = np.asarray(xyz_base, dtype=np.float64)
    p_c = T[:3, :3].T @ (p_w - T[:3, 3])
    z = float(p_c[2])
    if z <= 1e-4:
        return None
    x = float(p_c[0] / z)
    y = float(p_c[1] / z)
    if len(coeffs) >= 5 and any(abs(float(c)) > 1e-12 for c in coeffs[:5]):
        k1, k2, p1, p2, k3 = coeffs[:5]
        r2 = x * x + y * y
        # Guard against Brown-Conrady polynomial fold-back on extreme off-FOV rays
        if r2 > 2.25:
            return None
        rad = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        if rad <= 0.25 or rad > 3.0:
            return None
        xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    else:
        xd, yd = x, y
    u = float(K[0, 0] * xd + K[0, 2])
    v = float(K[1, 1] * yd + K[1, 2])
    return (u, v, z)


def project_arm_self_mask(
    calib: CameraCalibration,
    arms: dict[str, ArmSnapshot],
    *,
    link_radius_m: float = 0.055,
    samples_per_segment: int = 12,
) -> np.ndarray:
    """Build a conservative boolean pixel mask covering BOTH left & right arms in `calib`'s image."""
    h, w = int(calib.height), int(calib.width)
    mask = np.zeros((h, w), dtype=bool)
    f_px = 0.5 * (float(calib.K[0][0]) + float(calib.K[1][1]))
    yy, xx = np.ogrid[:h, :w]

    for arm_name, snap in arms.items():
        pts = list(snap.link_points_base)
        using_tcp_fallback = not pts
        if using_tcp_fallback:
            # Never mask the open grasp-center gap in a camera mounted on the same arm!
            if calib.camera_id.startswith(f"{arm_name}_"):
                continue
            pts = [snap.tcp_xyz]
        seg_pairs = [(pts[0], pts[0])] if len(pts) == 1 else list(zip(pts[:-1], pts[1:]))
        eff_radius = 0.025 if using_tcp_fallback else link_radius_m
        min_z = 0.25 if using_tcp_fallback else 0.08
        for pa, pb in seg_pairs:
            a = np.asarray(pa, dtype=np.float64)
            b = np.asarray(pb, dtype=np.float64)
            n = 1 if len(pts) == 1 else max(2, samples_per_segment)
            for k in range(n):
                t = 0.0 if n == 1 else k / (n - 1)
                p = a + (b - a) * t
                proj = project_point(calib, p)
                if proj is None:
                    continue
                u, v, z = proj
                if z < min_z:
                    continue
                r_px = max(4.0, (eff_radius / z) * f_px)
                if u + r_px < 0 or u - r_px >= w or v + r_px < 0 or v - r_px >= h:
                    continue
                u0 = max(0, int(math.floor(u - r_px)))
                u1 = min(w, int(math.ceil(u + r_px)) + 1)
                v0 = max(0, int(math.floor(v - r_px)))
                v1 = min(h, int(math.ceil(v + r_px)) + 1)
                sub_dx = xx[0, u0:u1] - u
                sub_dy = yy[v0:v1, 0] - v
                disk = (sub_dx[None, :] ** 2 + sub_dy[:, None] ** 2) <= (r_px * r_px)
                mask[v0:v1, u0:u1] |= disk
    return mask


def refine_local_moment(
    rgb: np.ndarray,
    seed_uv: tuple[float, float],
    *,
    radius_px: int = 24,
    contrast_percentile: float = 65.0,
) -> dict[str, Any]:
    """Local appearance-adaptive spatial-moment refinement anchored at VLM keypoint `seed_uv` (Appendix D.1 Eq. 5).

    Computes foreground weights purely by local color contrast against the ROI border ring
    (ZERO global hardcoded HSV/RGB thresholds!), then evaluates:
      u_bar = (1/Z) sum w(x) x
      Sigma = (1/Z) sum w(x) (x - u_bar)(x - u_bar)^T
      psi   = 0.5 * atan2(2*Sigma_xy, Sigma_xx - Sigma_yy)  in (-90 deg, +90 deg]
    """
    h, w = rgb.shape[:2]
    cu, cv = float(seed_uv[0]), float(seed_uv[1])
    r = max(6, min(120, int(radius_px)))
    x0 = max(0, int(round(cu - r)))
    y0 = max(0, int(round(cv - r)))
    x1 = min(w, int(round(cu + r)) + 1)
    y1 = min(h, int(round(cv + r)) + 1)
    if (x1 - x0) < 5 or (y1 - y0) < 5:
        return {
            "refined_uv": [round(cu, 2), round(cv, 2)],
            "yaw_deg": 0.0,
            "anisotropy": 1.0,
            "valid": False,
            "reason": "roi_too_small",
        }

    patch = rgb[y0:y1, x0:x1].astype(np.float64)
    # Estimate local background color from the 2-px perimeter of the ROI (adapts to any tabletop/lighting!)
    border = np.concatenate(
        [
            patch[:2, :, :].reshape(-1, 3),
            patch[-2:, :, :].reshape(-1, 3),
            patch[:, :2, :].reshape(-1, 3),
            patch[:, -2:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_rgb = np.median(border, axis=0)
    dist = np.linalg.norm(patch - bg_rgb[None, None, :], axis=2)

    # Smooth Gaussian prior around VLM's seed keypoint to keep refinement strictly local
    yy, xx = np.mgrid[y0:y1, x0:x1]
    sigma_s = max(4.0, 0.55 * float(r))
    spatial = np.exp(-0.5 * (((xx - cu) ** 2 + (yy - cv) ** 2) / (sigma_s * sigma_s)))

    thr = float(np.percentile(dist, contrast_percentile))
    fg = np.maximum(0.0, dist - thr) * spatial
    z_sum = float(fg.sum())
    if z_sum <= 1e-8:
        return {
            "refined_uv": [round(cu, 2), round(cv, 2)],
            "yaw_deg": 0.0,
            "anisotropy": 1.0,
            "valid": False,
            "reason": "low_local_contrast",
        }

    u_bar = float((fg * xx).sum() / z_sum)
    v_bar = float((fg * yy).sum() / z_sum)
    du = xx - u_bar
    dv = yy - v_bar
    s_xx = float((fg * du * du).sum() / z_sum)
    s_yy = float((fg * dv * dv).sum() / z_sum)
    s_xy = float((fg * du * dv).sum() / z_sum)

    psi_rad = 0.5 * math.atan2(2.0 * s_xy, s_xx - s_yy)
    psi_deg = math.degrees(psi_rad)
    cov = np.array([[s_xx, s_xy], [s_xy, s_yy]], dtype=np.float64)
    eigvals = np.sort(np.maximum(1e-9, np.linalg.eigvalsh(cov)))
    anisotropy = float(math.sqrt(eigvals[1] / eigvals[0]))

    return {
        "refined_uv": [round(u_bar, 2), round(v_bar, 2)],
        "yaw_deg": round(psi_deg, 2),
        "anisotropy": round(anisotropy, 3),
        "shift_px": round(math.hypot(u_bar - cu, v_bar - cv), 2),
        "valid": True,
        "reason": "",
    }


def triangulate(
    scene: SceneRef,
    sightings: Sequence[PixelSighting],
    calibs: dict[str, CameraCalibration],
    *,
    estimate_id: str,
    max_skew_s: float = 0.10,
    min_parallax_deg: float = 1.0,
    max_residual_px: float = 3.0,
    min_depth_m: float = 0.05,
    max_depth_m: float = 3.00,
    check_third_view_bounds: bool = True,
    third_view_occluded_masks: dict[str, np.ndarray] | None = None,
) -> PointEstimate:
    """Closed-form multi-view ray triangulation with Native-RUA geometric validity gates (Eq. 1 & Appendix D.2)."""
    views = tuple(s.camera_id for s in sightings)

    def _reject(
        reason: str,
        *,
        residual_px: float | None = None,
        baseline_deg: float | None = None,
        skew_gap_mm: float | None = None,
        mm_per_px: float | None = None,
    ) -> PointEstimate:
        return PointEstimate(
            estimate_id=estimate_id,
            scene_id=scene.scene_id,
            state_version=scene.state_version,
            calib_rev=scene.calib_rev,
            method="triangulate",
            xyz_m=None,
            residual_px=residual_px,
            baseline_deg=baseline_deg,
            skew_gap_mm=skew_gap_mm,
            mm_per_px=mm_per_px,
            support_views=views,
            quality_ok=False,
            reject_reason=reason,
        )

    if len(sightings) < 2:
        return _reject("need_at_least_two_sightings")
    if len(set(views)) != len(views):
        return _reject("duplicate_camera_in_sightings")
    tags = {s.landmark_tag for s in sightings}
    if len(tags) != 1:
        return _reject(f"mismatched_landmark_tags:{sorted(tags)}")

    # Calibration revision & temporal synchronization verification
    ts_list: list[float] = []
    for s in sightings:
        if s.camera_id not in calibs:
            return _reject(f"missing_calibration:{s.camera_id}")
        c = calibs[s.camera_id]
        if c.calib_rev != scene.calib_rev:
            return _reject(f"calibration_rev_mismatch:{s.camera_id}")
        ts_list.append(float(scene.camera_timestamps_s.get(s.camera_id, c.captured_at_s)))
    if ts_list and (max(ts_list) - min(ts_list)) > max_skew_s:
        return _reject(f"temporal_skew_exceeded:{max(ts_list) - min(ts_list):.3f}s")

    # Closed-form linear least-squares intersection (Eq. 1 & Eq. 8):
    #   p_hat = (sum_v P_perp,v)^(-1) (sum_v P_perp,v o_v)
    origins: list[np.ndarray] = []
    dirs: list[np.ndarray] = []
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    for s in sightings:
        o, d = pixel_to_ray(calibs[s.camera_id], s.uv)
        origins.append(o)
        dirs.append(d)
        P_perp = np.eye(3, dtype=np.float64) - np.outer(d, d)
        A += P_perp
        b += P_perp @ o

    # Gate 1: Parallax sufficiency (theta_min = 1.0 deg per Appendix D.2)
    max_ang = 0.0
    for i in range(len(dirs)):
        for j in range(i + 1, len(dirs)):
            cos_a = float(np.clip(abs(np.dot(dirs[i], dirs[j])), 0.0, 1.0))
            max_ang = max(max_ang, math.degrees(math.acos(cos_a)))
    if max_ang < min_parallax_deg:
        return _reject(f"insufficient_parallax:{max_ang:.2f}deg<{min_parallax_deg:.1f}deg", baseline_deg=max_ang)

    cond = float(np.linalg.cond(A))
    if not math.isfinite(cond) or cond > 1e6:
        return _reject(f"ill_conditioned_rays:cond={cond:.1f}", baseline_deg=max_ang)

    xyz = np.linalg.solve(A, b)

    # Diagnostic inter-ray skew gap: 2 * max_v ||P_perp,v (p_hat - o_v)||_2 (Appendix D.2 p.35)
    perp_dists_m: list[float] = []
    mm_per_px_vals: list[float] = []
    for s, o, d in zip(sightings, origins, dirs):
        v_rel = xyz - o
        perp = v_rel - float(np.dot(v_rel, d)) * d
        perp_dists_m.append(float(np.linalg.norm(perp)))
        f_px = 0.5 * (float(calibs[s.camera_id].K[0][0]) + float(calibs[s.camera_id].K[1][1]))
        depth_est = max(0.05, float(np.dot(v_rel, d)))
        mm_per_px_vals.append((depth_est / max(1.0, f_px)) * 1000.0)
    skew_gap_mm = 2.0 * max(perp_dists_m) * 1000.0
    mm_per_px = float(np.mean(mm_per_px_vals))

    # Gate 2 & 3: Positive cheirality + reprojection consistency (tau_reproj = 3.0 px per Appendix D.2)
    residuals: list[float] = []
    for s in sightings:
        c = calibs[s.camera_id]
        proj = project_point(c, xyz)
        if proj is None:
            return _reject(
                f"negative_depth_behind_camera:{s.camera_id}",
                baseline_deg=max_ang,
                skew_gap_mm=skew_gap_mm,
                mm_per_px=mm_per_px,
            )
        u_hat, v_hat, z_cam = proj
        if z_cam < min_depth_m or z_cam > max_depth_m:
            return _reject(
                f"depth_out_of_range:{s.camera_id}:{z_cam:.3f}m",
                baseline_deg=max_ang,
                skew_gap_mm=skew_gap_mm,
                mm_per_px=mm_per_px,
            )
        err_px = math.hypot(u_hat - float(s.uv[0]), v_hat - float(s.uv[1]))
        residuals.append(err_px)

    max_res = max(residuals)
    if max_res > max_residual_px:
        return _reject(
            f"reprojection_error_too_high:{max_res:.2f}px>{max_residual_px:.1f}px"
            f"(skew_gap={skew_gap_mm:.1f}mm,sens={mm_per_px:.2f}mm/px)",
            residual_px=max_res,
            baseline_deg=max_ang,
            skew_gap_mm=skew_gap_mm,
            mm_per_px=mm_per_px,
        )

    # Optional third-view consistency check: verify 3D point doesn't project behind a 3rd camera or inside arm occlusion
    if check_third_view_bounds:
        for cid, c in calibs.items():
            if cid in views:
                continue
            proj = project_point(c, xyz)
            if proj is None:
                continue
            u3, v3, _ = proj
            if third_view_occluded_masks and cid in third_view_occluded_masks:
                m = third_view_occluded_masks[cid]
                ui, vi = int(round(u3)), int(round(v3))
                if 0 <= vi < m.shape[0] and 0 <= ui < m.shape[1] and bool(m[vi, ui]):
                    return _reject(
                        f"occluded_by_arm_in_third_view:{cid}",
                        residual_px=max_res,
                        baseline_deg=max_ang,
                        skew_gap_mm=skew_gap_mm,
                        mm_per_px=mm_per_px,
                    )

    return PointEstimate(
        estimate_id=estimate_id,
        scene_id=scene.scene_id,
        state_version=scene.state_version,
        calib_rev=scene.calib_rev,
        method="triangulate",
        xyz_m=(float(xyz[0]), float(xyz[1]), float(xyz[2])),
        residual_px=float(max_res),
        baseline_deg=float(max_ang),
        skew_gap_mm=float(skew_gap_mm),
        mm_per_px=float(mm_per_px),
        support_views=views,
        quality_ok=True,
        reject_reason="",
    )


def fit_support_plane(
    scene: SceneRef,
    points_xyz: Sequence[Sequence[float]],
    *,
    plane_id: str,
    max_rms_m: float = 0.012,
    min_spread_m: float = 0.02,
) -> SupportPlane:
    """SVD support-plane calibration `(n, h0)` from M >= 3 non-collinear 3D points (Appendix D.2 p.35).

    Solves centered SVD of `[s_1 - s_bar, ..., s_M - s_bar]^T`, taking the right singular vector
    with smallest singular value oriented so `n_z > 0`, and `h_0 = n^T s_bar`.
    """
    pts = np.asarray([list(p) for p in points_xyz], dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 3:
        return SupportPlane(
            plane_id=plane_id,
            scene_id=scene.scene_id,
            state_version=scene.state_version,
            calib_rev=scene.calib_rev,
            normal=(0.0, 0.0, 1.0),
            offset_h0=0.0,
            rms_error_m=999.0,
            num_points=int(pts.shape[0]) if pts.ndim == 2 else 0,
            quality_ok=False,
            reject_reason="need_at_least_three_3d_points",
        )

    centroid = pts.mean(axis=0)
    centered = pts - centroid[None, :]
    _, svals, vh = np.linalg.svd(centered, full_matrices=False)
    # Require second singular value to be non-degenerate (non-collinear support points!)
    if float(svals[1]) < min_spread_m:
        return SupportPlane(
            plane_id=plane_id,
            scene_id=scene.scene_id,
            state_version=scene.state_version,
            calib_rev=scene.calib_rev,
            normal=(0.0, 0.0, 1.0),
            offset_h0=float(centroid[2]),
            rms_error_m=999.0,
            num_points=int(pts.shape[0]),
            quality_ok=False,
            reject_reason=f"collinear_support_points:s2={float(svals[1]):.4f}m",
        )

    normal = vh[-1].copy()
    normal /= np.linalg.norm(normal)
    if normal[2] < 0.0:
        normal = -normal
    h0 = float(np.dot(normal, centroid))
    residuals = centered @ normal
    rms = float(np.sqrt(np.mean(residuals * residuals)))
    if rms > max_rms_m or abs(float(normal[2])) < 0.2:
        return SupportPlane(
            plane_id=plane_id,
            scene_id=scene.scene_id,
            state_version=scene.state_version,
            calib_rev=scene.calib_rev,
            normal=(float(normal[0]), float(normal[1]), float(normal[2])),
            offset_h0=h0,
            rms_error_m=rms,
            num_points=int(pts.shape[0]),
            quality_ok=False,
            reject_reason=f"plane_fit_residual_or_tilt_exceeded:rms={rms:.4f}m,nz={normal[2]:.3f}",
        )

    return SupportPlane(
        plane_id=plane_id,
        scene_id=scene.scene_id,
        state_version=scene.state_version,
        calib_rev=scene.calib_rev,
        normal=(float(normal[0]), float(normal[1]), float(normal[2])),
        offset_h0=h0,
        rms_error_m=rms,
        num_points=int(pts.shape[0]),
        quality_ok=True,
        reject_reason="",
    )


def ray_plane_intersect(
    scene: SceneRef,
    calib: CameraCalibration,
    uv: tuple[float, float],
    plane_or_z: float | SupportPlane,
    *,
    estimate_id: str,
    min_depth_m: float = 0.05,
    max_depth_m: float = 3.00,
) -> PointEstimate:
    """Single-view calibrated ray intersection with horizontal plane `z=z_m` or fitted `SupportPlane` (Eq. 8)."""
    if isinstance(plane_or_z, SupportPlane):
        if not plane_or_z.quality_ok:
            return PointEstimate(
                estimate_id=estimate_id,
                scene_id=scene.scene_id,
                state_version=scene.state_version,
                calib_rev=scene.calib_rev,
                method="plane_intersect",
                xyz_m=None,
                support_views=(calib.camera_id,),
                quality_ok=False,
                reject_reason=f"invalid_support_plane:{plane_or_z.reject_reason}",
            )
        normal = np.asarray(plane_or_z.normal, dtype=np.float64)
        h0 = float(plane_or_z.offset_h0)
    else:
        normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        h0 = float(plane_or_z)

    o, d = pixel_to_ray(calib, uv)
    denom = float(np.dot(normal, d))
    if abs(denom) < 1e-6:
        return PointEstimate(
            estimate_id=estimate_id,
            scene_id=scene.scene_id,
            state_version=scene.state_version,
            calib_rev=scene.calib_rev,
            method="plane_intersect",
            xyz_m=None,
            support_views=(calib.camera_id,),
            quality_ok=False,
            reject_reason="ray_parallel_to_support_plane",
        )
    t = (h0 - float(np.dot(normal, o))) / denom
    if t < min_depth_m or t > max_depth_m:
        return PointEstimate(
            estimate_id=estimate_id,
            scene_id=scene.scene_id,
            state_version=scene.state_version,
            calib_rev=scene.calib_rev,
            method="plane_intersect",
            xyz_m=None,
            support_views=(calib.camera_id,),
            quality_ok=False,
            reject_reason=f"plane_intersection_depth_invalid:{t:.3f}m",
        )
    p = o + t * d
    f_px = 0.5 * (float(calib.K[0][0]) + float(calib.K[1][1]))
    mm_per_px = (t / max(1.0, f_px)) * 1000.0
    return PointEstimate(
        estimate_id=estimate_id,
        scene_id=scene.scene_id,
        state_version=scene.state_version,
        calib_rev=scene.calib_rev,
        method="plane_intersect",
        xyz_m=(float(p[0]), float(p[1]), float(p[2])),
        residual_px=0.0,
        mm_per_px=float(mm_per_px),
        support_views=(calib.camera_id,),
        quality_ok=True,
        reject_reason="",
    )
