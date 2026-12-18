#!/usr/bin/env python3
"""Opt-in Zero-Leakage RoboDojo Simulator Oracle State Hook for Offline Visual-Grid Data Collection.

ONLY runs when `NATIVERUA_ORACLE_STATE_DIR` env var is set (NEVER set during evaluation or online RL!).
Strictly enforces zero Eval_Layout leakage: rejects any layout_path containing Eval_Layout or layout_group in {0,1,2}.
"""
from __future__ import annotations

import json, math, os, tempfile
from pathlib import Path
from typing import Any
import numpy as np


def assert_zero_leakage(layout_path: str | None, layout_group: int | None, layout_id: int | None) -> None:
    lp = str(layout_path or "")
    if "Eval_Layout" in lp or "/eval/" in lp.lower():
        raise RuntimeError(f"ZERO-LEAKAGE VIOLATION: Eval_Layout forbidden in oracle hook: {lp}")
    if layout_group is not None and int(layout_group) in (0, 1, 2):
        raise RuntimeError(f"ZERO-LEAKAGE VIOLATION: eval layout_group={layout_group} forbidden!")
    if layout_id is not None and int(layout_id) < 100:
        raise RuntimeError(f"ZERO-LEAKAGE VIOLATION: eval layout_id={layout_id} < 100 forbidden!")


def _project_cv(k_list, t_world_cam_list, width: int, height: int, pt_world: np.ndarray) -> list[float] | None:
    if k_list is None or t_world_cam_list is None:
        return None
    K = np.asarray(k_list, dtype=float)
    T_wc = np.asarray(t_world_cam_list, dtype=float)
    # T_episode_camera is OpenCV camera-to-world (x right, y down, z forward)
    R = T_wc[:3, :3]
    t = T_wc[:3, 3]
    cam_pt = R.T @ (np.asarray(pt_world, dtype=float) - t)
    z = float(cam_pt[2])
    if z <= 1e-5:
        return None
    u = float(K[0, 0] * cam_pt[0] / z + K[0, 2])
    v = float(K[1, 1] * cam_pt[1] / z + K[1, 2])
    if not (-5.0 <= u <= width + 5.0 and -5.0 <= v <= height + 5.0):
        return None
    return [round(u, 1), round(v, 1)]


def _to_list(x):
    if hasattr(x, "cpu"):
        x = x.cpu().numpy()
    return [round(float(v), 5) for v in np.asarray(x, dtype=float).reshape(-1)]


def _extract_functional_points(lm, obj_rec: dict, inst_name: str, env_idx: int = 0) -> dict[str, list[list[float]]]:
    out: dict[str, list[list[float]]] = {}
    meta = None
    try:
        pt = lm.instance_type_by_env[env_idx].get(inst_name)
        if pt:
            meta = lm.object_records_by_type[pt.capitalize()].metadata_by_env[env_idx].get(inst_name)
    except Exception:
        meta = None
    if not isinstance(meta, dict):
        return out
    for role in ("active", "passive"):
        fdict = (meta.get(role) or {}).get("functional") or {}
        for tag in fdict.keys():
            try:
                pts = lm.get_functional_points(tag=tag, type=role, config=meta, ret="list", obj_name=inst_name, env_idx=env_idx)
                if pts:
                    out[f"{role}:{tag}"] = [[round(float(v), 5) for v in p[:3]] for p in pts]
            except Exception:
                pass
    return out


def dump_oracle_state(backend: Any, snapshot: dict) -> None:
    out_dir = os.environ.get("NATIVERUA_ORACLE_STATE_DIR", "").strip()
    if not out_dir:
        return
    init_ref = getattr(backend, "last_init_ref", None) or {}
    assert_zero_leakage(
        init_ref.get("layout_path"),
        init_ref.get("layout_group"),
        init_ref.get("layout_id"),
    )

    env = backend.env
    lm = env.scene_manager.layout_manager
    frames = snapshot.get("frames") or {}

    def proj_all(pt):
        res = {}
        for cname in ("head", "left_wrist", "right_wrist"):
            fe = frames.get(cname)
            if fe:
                uv = _project_cv(fe.get("K"), fe.get("T_episode_camera"), int(fe["width"]), int(fe["height"]), pt)
                if uv is not None:
                    res[cname] = uv
        return res

    objects = {}
    clutter_count = 0
    for typ in ("Rigid", "Articulation", "Garment", "Geometry"):
        try:
            recs = lm.get_layout_records(0, typ)
        except Exception:
            recs = []
        for rec in recs:
            inst_name = rec.get("inst_name") or ""
            label = rec.get("label") or rec.get("category") or inst_name
            cat = rec.get("category") or ""
            # Separate Clutter distractors from task objects
            if "clutter" in inst_name.lower() or "clutter" in str(label).lower() or rec.get("is_clutter"):
                clutter_count += 1
                continue
            try:
                pos, rot = lm.get_instance_pose(inst_name=inst_name, env_idx=0)
                pos_np = np.asarray(pos.cpu().numpy() if hasattr(pos, "cpu") else pos, dtype=float).reshape(3)
                rot_list = _to_list(rot)
            except Exception:
                continue

            bbox_info = None
            center_pt = pos_np
            try:
                verts = lm.get_instance_bbox_vertices(inst_name, 0)
                if verts is not None:
                    v = np.asarray(verts, dtype=float).reshape(-1, 3)
                    # Check if vertices are in local frame (near 0) vs world frame
                    if np.linalg.norm(v.mean(axis=0)) < 0.45 and np.linalg.norm(pos_np) > 0.5:
                        T = lm.to_transformation_matrix(pos, rot)
                        v_w = (v @ T[:3, :3].T) + T[:3, 3]
                    else:
                        v_w = v
                    mn = v_w.min(axis=0)
                    mx = v_w.max(axis=0)
                    c = 0.5 * (mn + mx)
                    center_pt = c
                    bbox_info = {
                        "min": [round(float(x), 4) for x in mn],
                        "max": [round(float(x), 4) for x in mx],
                        "center": [round(float(x), 4) for x in c],
                        "size": [round(float(x), 4) for x in (mx - mn)],
                    }
            except Exception:
                pass

            fpts = _extract_functional_points(lm, rec, inst_name, 0)
            fpts_uv = {k: [proj_all(np.asarray(p, dtype=float)) for p in plist] for k, plist in fpts.items()}

            key = str(label)
            if key in objects:
                key = f"{label}__{inst_name}"
            objects[key] = {
                "inst_name": inst_name,
                "label": str(label),
                "raw_label": rec.get("label"),
                "has_label": bool(rec.get("label")),
                "category": str(cat),
                "category_idx": rec.get("category_idx"),
                "type": typ,
                "pos": [round(float(x), 5) for x in pos_np],
                "rot_wxyz": rot_list,
                "bbox": bbox_info,
                "uv": proj_all(center_pt),
                "uv_pos": proj_all(pos_np),
                "functional_pts": fpts,
                "functional_uv": fpts_uv,
            }

    payload = {
        "episode_id": backend.episode_id,
        "task": getattr(backend, "task", None) or getattr(backend, "task_name", None),
        "layout_group": init_ref.get("layout_group"),
        "layout_id": init_ref.get("layout_id"),
        "step": int(env.take_action_cnt[0]),
        "step_lim": int(getattr(env, "step_lim", 0)),
        "instruction": str(env.obs_manager.instruction[0]) if hasattr(env, "obs_manager") else "",
        "clutter_count": clutter_count,
        "objects": objects,
    }
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    target = Path(out_dir) / f"{backend.episode_id}.json"
    fd, tmp = tempfile.mkstemp(prefix=".oracle_", suffix=".json", dir=out_dir)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, target)
