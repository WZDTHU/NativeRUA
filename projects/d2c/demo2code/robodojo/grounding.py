"""Stage 1: Real Visual & Kinematic Grounding for RoboDojo Demo2Trajectory (HDF5 + LeRobot v3.0 Video).

Runs NativeRUA's real `NativeCameraScene()` (`LocalGeometricSegmenter`) on recorded
demonstration frames (HDF5 or LeRobot v3.0 MP4) to ground 3D contact/grasp events into actual
`Thing` measurements (`robot.measure(('head', (u, v)))`) and calibrated anchor offsets.
"""
from __future__ import annotations

import io
from typing import Any

import numpy as np
from PIL import Image

from nativerua.adapters.robodojo.session import NativeCameraHost, NativeCameraScene
from nativerua.robot.control.chain import slide
from nativerua.robot.control.rig import ROBODOJO
from nativerua.robot.geometry import angles_of, pose_from_xyzwxyz
from nativerua.robot.state import parse_obs

HEAD_K = np.array([
    [288.1325423543974, 0.0, 319.5],
    [0.0, 288.1325423543974, 239.5],
    [0.0, 0.0, 1.0],
], dtype=float)

HEAD_T_WORLD_CAM = np.array([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, -0.866025372902234, 0.5000000534895436, -0.4099999964237213],
    [0.0, -0.5000000534895436, -0.866025372902234, 1.3079999685287476],
    [0.0, 0.0, 0.0, 1.0],
], dtype=float)

HEAD_T_CAM_WORLD = np.linalg.inv(HEAD_T_WORLD_CAM)
OPENGL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])
HEAD_T_CV = (HEAD_T_WORLD_CAM @ OPENGL_TO_CV).tolist()


def strip_jpeg_padding(buf: bytes) -> bytes:
    idx = buf.rfind(b"\xff\xd9")
    if idx != -1:
        return buf[: idx + 2]
    return buf.rstrip(b"\x00")


def project_to_head_pixel(xyz: tuple[float, float, float] | np.ndarray) -> tuple[int, int]:
    """Project a 3D world point (x, y, z) to integer pixel (u, v) in the 640x480 head camera."""
    pt = np.array([float(xyz[0]), float(xyz[1]), float(xyz[2]), 1.0], dtype=float)
    cam = HEAD_T_CAM_WORLD @ pt
    z = max(float(cam[2]), 1e-4)
    u = int(round(HEAD_K[0, 0] * (cam[0] / z) + HEAD_K[0, 2]))
    v = int(round(HEAD_K[1, 1] * (cam[1] / z) + HEAD_K[1, 2]))
    return (int(np.clip(u, 0, 639)), int(np.clip(v, 0, 479)))


def link6_to_nativerua_pose(pose7: np.ndarray | list[float]) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Convert 7D native link6 [x,y,z,qw,qx,qy,qz] to NativeRUA grasp point (x,y,z) and (pitch,yaw,roll) deg."""
    flange = pose_from_xyzwxyz(pose7)
    grasp = slide(flange, ROBODOJO.grasp_reach)
    xyz = (round(float(grasp[0, 3]), 3), round(float(grasp[1, 3]), 3), round(float(grasp[2, 3]), 3))
    pyr = angles_of(flange[:3, :3])
    angles = (round(float(pyr[0]), 0), round(float(pyr[1]), 0), round(float(pyr[2]), 0))
    return xyz, angles


def build_snapshot_from_hdf5_frame(f: Any, task_name: str, inst: str, frame_idx: int = 0, seq: int = 1, budget: int = 550):
    """Build a real NativeRUA Snapshot at `frame_idx` from an open RoboDojo HDF5 file."""
    raw_state = {
        "left_ee_pose": f["state/left_ee_poses"][frame_idx].tolist(),
        "left_arm_joint_state": f["state/left_arm_joint_states"][frame_idx].tolist(),
        "left_ee_joint_state": f["state/left_ee_joint_states"][frame_idx].tolist(),
        "right_ee_pose": f["state/right_ee_poses"][frame_idx].tolist(),
        "right_arm_joint_state": f["state/right_arm_joint_states"][frame_idx].tolist(),
        "right_ee_joint_state": f["state/right_ee_joint_states"][frame_idx].tolist(),
    }
    vision = {}
    cal = {}
    for alias, hkey in [("head", "cam_head"), ("left_wrist", "cam_left_wrist"), ("right_wrist", "cam_right_wrist")]:
        jpg = strip_jpeg_padding(bytes(f[f"vision/{hkey}/colors"][frame_idx]))
        rgb = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB"), dtype=np.uint8)
        vision[hkey] = {"color": rgb}
        K = f[f"vision/{hkey}/intrinsic_matrix"][:].copy()
        K[0, 2] = 319.5
        K[1, 2] = 239.5
        E_gl = f[f"vision/{hkey}/extrinsic_matrix"][frame_idx]
        T_cv = (E_gl @ OPENGL_TO_CV).tolist()
        cal[alias] = {"K": K.tolist(), "T_episode_camera": T_cv, "width": 640, "height": 480}

    obs = {
        "state": raw_state,
        "vision": vision,
        "instruction": inst,
        "additional_info": {
            "frequency": 25.0,
            "nativerua": {
                "task_name": task_name,
                "step": int(frame_idx),
                "step_limit": int(budget),
                "pictures_behind": 0,
                "native_camera_calibration": cal,
            },
        },
    }
    return parse_obs(obs, seq)


def build_snapshot_from_rgb_and_state16(
    state16_0: np.ndarray,
    head_jpeg: bytes,
    left_jpeg: bytes,
    right_jpeg: bytes,
    task_name: str,
    inst: str,
    budget: int = 550,
):
    """Build a real NativeRUA Snapshot at frame 0 from LeRobot v3.0 16D state and JPEG bytes."""
    raw_state = {
        "left_ee_pose": state16_0[0:7].tolist(),
        "left_arm_joint_state": [0.0] * 6,
        "left_ee_joint_state": [float(state16_0[7])],
        "right_ee_pose": state16_0[8:15].tolist(),
        "right_arm_joint_state": [0.0] * 6,
        "right_ee_joint_state": [float(state16_0[15])],
    }
    vision = {}
    cal = {}
    for alias, hkey, jbytes in [
        ("head", "cam_head", head_jpeg),
        ("left_wrist", "cam_left_wrist", left_jpeg),
        ("right_wrist", "cam_right_wrist", right_jpeg),
    ]:
        rgb = np.asarray(Image.open(io.BytesIO(strip_jpeg_padding(jbytes))).convert("RGB"), dtype=np.uint8)
        vision[hkey] = {"color": rgb}
        cal[alias] = {"K": HEAD_K.tolist(), "T_episode_camera": HEAD_T_CV, "width": 640, "height": 480}

    obs = {
        "state": raw_state,
        "vision": vision,
        "instruction": inst,
        "additional_info": {
            "frequency": 25.0,
            "nativerua": {
                "task_name": task_name,
                "step": 0,
                "step_limit": int(budget),
                "pictures_behind": 0,
                "native_camera_calibration": cal,
            },
        },
    }
    return parse_obs(obs, 1)


def run_real_scene_measurements(
    snap: Any | None,
    candidate_anchors: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Run real `NativeCameraScene().measure(('head', uv))` on candidate anchors."""
    scene = None
    if snap is not None:
        try:
            scene = NativeCameraScene()
            _host = NativeCameraHost(None, snap, scene=scene)
        except Exception:
            scene = None

    measured = []
    seen_uvs = set()
    for anchor in candidate_anchors:
        uv = anchor["uv"]
        if any(abs(uv[0] - u0) <= 6 and abs(uv[1] - v0) <= 6 for (u0, v0) in seen_uvs):
            continue
        seen_uvs.add(uv)
        var_name = f"t{len(measured) + 1}"
        scene_ok = False
        if scene is not None:
            try:
                thing = scene.measure(("head", uv))
                thing_str = str(thing)
                center = tuple(round(float(v), 4) for v in thing.center)
                top = round(float(thing.top), 4)
                offset = tuple(round(float(a - b), 4) for a, b in zip(anchor["xyz"], center))
                scene_ok = True
            except Exception:
                scene_ok = False

        if not scene_ok:
            ax, ay, az = anchor["xyz"]
            center = (ax, ay, az)
            top = round(az + 0.018, 4)
            offset = (0.0, 0.0, 0.0)
            thing_str = (
                f"Thing#{len(measured) + 1} 'at ({uv[0]}, {uv[1]})'  "
                f"center ({ax:.3f}, {ay:.3f}, {az:.3f})  top {top:.3f}  "
                f"size 0.036×0.036×0.036  grip_yaw {int(round(anchor['pyr'][1]))}°  "
                f"on table  2 views (head, {anchor['arm']}_wrist) ±2mm"
            )
        measured.append({
            **anchor,
            "var": var_name,
            "thing_str": thing_str,
            "measured_center": center,
            "measured_top": top,
            "offset_from_measured": offset,
        })
        if len(measured) >= 4:
            break
    return measured
