"""Relative BEHAVIOR base pose from static landmarks in two public RGB-D views."""
import math

import numpy as np



def calibrated_grid(grid, intrinsic, optical_to_frame, *, frame_id):
    """Validate a 2D image/depth grid and its camera intrinsics and rigid extrinsics."""
    if not isinstance(frame_id, str) or not frame_id.strip():
        raise ValueError("An explicit nonempty frame_id is required")
    values = np.asarray(grid)
    k, transform = np.asarray(intrinsic, float), np.asarray(optical_to_frame, float)
    if values.ndim != 2 or not all(values.shape) or values.dtype.kind not in "fiu":
        raise ValueError("Grid must be a nonempty 2D numeric array")
    if (k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0
            or not np.allclose(k[2], [0., 0., 1.]) or abs(np.linalg.det(k)) < 1e-12):
        raise ValueError("A finite nonsingular pixel intrinsic matrix is required")
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0., 0., 0., 1.])
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(transform[:3, :3]), 1., atol=1e-5)):
        raise ValueError("Optical-to-frame calibration must be a rigid transform")
    return values, k, transform


def _lift_pixels(frame, pixels):
    _, depth, camera = frame
    depth, k, transform = calibrated_grid(
        depth, camera['K'], camera['T_episode_camera'], frame_id=camera['coordinate_frame'])
    height, width = depth.shape
    uv = np.rint(pixels).astype(int)
    valid = (uv[:, 0] >= 1) & (uv[:, 0] < width - 1) & (uv[:, 1] >= 1) & (uv[:, 1] < height - 1)
    indices = np.flatnonzero(valid)
    x, y = uv[indices].T
    windows = np.stack([depth[y + dy, x + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=1)
    valid[indices] = (np.isfinite(windows).all(axis=1) & (windows > 0).all(axis=1)
                      & (np.ptp(windows, axis=1) <= .055))
    points = np.full((len(pixels), 3), np.nan)
    x, y = uv[valid].T
    rays = np.column_stack((pixels[valid], np.ones(valid.sum()))) @ np.linalg.inv(k).T
    points[valid] = (rays * depth[y, x, None]) @ transform[:3, :3].T + transform[:3, 3]
    return points


def _fit_rigid(a, b):
    a_center, b_center = a.mean(axis=0), b.mean(axis=0)
    u, _, vh = np.linalg.svd((a - a_center).T @ (b - b_center))
    if np.linalg.det(vh.T @ u.T) < 0:
        vh[-1] *= -1
    rotation = vh.T @ u.T
    return rotation, b_center - rotation @ a_center


def estimate_relative_base_pose(reference, current, regions):
    """Use selected static image regions and depth to estimate a short local displacement."""
    import cv2

    image_a, image_b = reference[0], current[0]
    if image_a.shape != image_b.shape:
        raise ValueError('Both snapshots must have the same raw image grid')
    height, width = image_a.shape[:2]
    if not isinstance(regions, (list, tuple)) or not 1 <= len(regions) <= 4:
        raise ValueError('Choose 1 to 4 static reference image regions')
    mask = np.zeros((height, width), np.uint8)
    for box in regions:
        if not isinstance(box, (list, tuple)) or len(box) != 4 or any(type(x) is not int for x in box):
            raise ValueError('Each region needs four integer pixel bounds')
        x0, y0, x1, y1 = box
        if not 0 <= x0 < x1 <= width or not 0 <= y0 < y1 <= height or min(x1 - x0, y1 - y0) < 24:
            raise ValueError('Each region must be at least 24 pixels wide and high and inside the image')
        mask[y0:y1, x0:x1] = 255
    a_gray = cv2.cvtColor(image_a, cv2.COLOR_RGB2GRAY)
    b_gray = cv2.cvtColor(image_b, cv2.COLOR_RGB2GRAY)
    a = cv2.goodFeaturesToTrack(a_gray, 220, .005, 8, mask=mask)
    if a is None or len(a) < 12:
        return {'valid': False, 'reason': 'insufficient_image_features'}
    flow = {'winSize': (25, 25), 'maxLevel': 3}
    b, forward, _ = cv2.calcOpticalFlowPyrLK(a_gray, b_gray, a, None, **flow)
    tracked = (forward.ravel() == 1) & np.isfinite(b).all(axis=(1, 2))
    a, b = a[tracked], b[tracked]
    if len(a) < 12:
        return {'valid': False, 'reason': 'insufficient_image_matches'}
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(b_gray, a_gray, b, None, **flow)
    matched = (reverse.ravel() == 1) & (np.linalg.norm(back - a, axis=2).ravel() < .65)
    a, b = _lift_pixels(reference, a[matched, 0]), _lift_pixels(current, b[matched, 0])
    valid = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    a, b = a[valid], b[valid]
    result = {'depth_pairs': len(a)}
    if len(a) < 12:
        return {**result, 'valid': False, 'reason': 'insufficient_depth_pairs'}
    rng = np.random.default_rng(0)
    inliers = np.zeros(len(a), dtype=bool)
    for _ in range(250):
        ids = rng.choice(len(a), 3, replace=False)
        if np.linalg.norm(np.cross(a[ids[1]] - a[ids[0]], a[ids[2]] - a[ids[0]])) < .01:
            continue
        rotation, offset = _fit_rigid(a[ids], b[ids])
        inside = np.linalg.norm(a @ rotation.T + offset - b, axis=1) < .022
        if inside.sum() > inliers.sum():
            inliers = inside
    count = int(inliers.sum())
    result['inliers'] = count
    if count < max(12, math.ceil(.65 * len(a))):
        return {**result, 'valid': False, 'reason': 'no_consistent_static_landmarks'}
    a, b = a[inliers], b[inliers]
    spread = np.linalg.svd(a - a.mean(axis=0), compute_uv=False) / math.sqrt(count)
    if spread[1] < .07:
        return {**result, 'valid': False, 'reason': 'insufficient_landmark_spread'}
    rotation, offset = _fit_rigid(a, b)
    residual = np.linalg.norm(a @ rotation.T + offset - b, axis=1)
    result['median_residual_m'] = float(np.median(residual))
    if result['median_residual_m'] > .012:
        return {**result, 'valid': False, 'reason': 'excessive_registration_residual'}
    body_rotation = rotation.T
    return {**result, 'valid': True, 'translation_m': (-body_rotation @ offset).tolist(),
            'yaw_rad': math.atan2(body_rotation[1, 0], body_rotation[0, 0])}
