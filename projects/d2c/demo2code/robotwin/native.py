"""Restore and compare official RoboTwin scenes and replay archived joint plans."""

from __future__ import annotations

from contextlib import contextmanager
import importlib
import math
from pathlib import Path
import random
import re
import sys

import numpy as np

from .archive import ARMS, _pose, _state, record_baseline


CAMERAS = ("head_camera", "left_camera", "right_camera")
POSITION_TOLERANCE_M = 0.0002
JOINT_TOLERANCE = 0.0002
ROTATION_TOLERANCE_RAD = 0.004


class SceneMismatch(ValueError):
    """Evidence that a native initialization differs from its frozen source."""


@contextmanager
def archived_model_catalog(module, episode):
    """Restore recorded asset variants, keeping the official RNG draws and actor creation."""
    label_order = {
        "place_a2b_left": ("{A}", "{B}"), "place_a2b_right": ("{A}", "{B}"),
        "place_object_scale": ("{B}",), "place_object_stand": ("{A}",), "put_object_cabinet": ("{A}",),
    }.get(episode.task, ())
    evidence = []
    if not label_order:
        yield evidence
        return
    original = module.get_available_model_ids

    def catalog(family, *args, **kwargs):
        # The archived scene records the selected variant. On newer installations
        # directory enumeration is sorted, so the same draw can select another ID.
        candidates = list(original(family, *args, **kwargs))
        key = label_order[len(evidence)]
        expected = episode.scene_info["info"][key]
        recorded_family, suffix = expected.rsplit("/base", 1)
        variant = int(suffix)
        if recorded_family != family or variant not in candidates:
            raise SceneMismatch(f"Cannot restore {key}={expected} from native family {family}: {candidates}")
        replay_rng = np.random.RandomState(0)
        replay_rng.set_state(np.random.get_state())
        slot = int(replay_rng.choice(len(candidates)))
        local = candidates[slot]
        recorded_slot = candidates.index(variant)
        candidates[slot], candidates[recorded_slot] = variant, local
        evidence.append({"label": key, "family": str(family), "native_variant": int(local),
                         "archived_variant": variant, "selected_index": slot, "catalog_size": len(candidates)})
        return candidates

    module.get_available_model_ids = catalog
    try:
        yield evidence
        if len(evidence) != len(label_order):
            raise SceneMismatch(f"Expected {len(label_order)} dynamic asset selections; observed {len(evidence)}")
    finally:
        module.get_available_model_ids = original


def _read_yaml(path):
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _json_native(value):
    if isinstance(value, np.ndarray):
        return _json_native(value.tolist())
    if isinstance(value, np.generic):
        return _json_native(value.item())
    if isinstance(value, dict):
        return {str(key): _json_native(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_native(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


class NativeSession:
    """Create one fully new official task per baseline or candidate replay."""

    def open(self, entry, episode, out, *, candidate: bool):
        task_name = entry["task"]
        if not re.fullmatch(r"[a-z][a-z0-9_]+", task_name):
            raise ValueError(f"Invalid RoboTwin task name {task_name!r}")
        if entry["source"] != episode.source or task_name != episode.task:
            raise ValueError("Source entry does not match the frozen RoboTwin episode")
        if episode.embodiment != "aloha-agilex" or episode.task_config not in {"demo_clean", "demo_randomized"}:
            raise ValueError("Expected an official clean or randomized ALOHA AgileX demonstration")
        directory = Path("env_cfg/task_config")
        config = _read_yaml(directory / f"{episode.task_config}.yml")
        if config["embodiment"] != [episode.embodiment]:
            raise ValueError("Native task configuration and frozen embodiment do not agree")
        robots = _read_yaml(directory / "_embodiment_config.yml")
        robot_dir = Path(robots[episode.embodiment]["file_path"]).resolve(strict=True)
        config.update(
            task_name=task_name, task_config=episode.task_config, embodiment_name=episode.embodiment,
            left_robot_file=str(robot_dir), right_robot_file=str(robot_dir), dual_arm_embodied=True,
            left_embodiment_config=_read_yaml(robot_dir / "config.yml"),
            right_embodiment_config=_read_yaml(robot_dir / "config.yml"),
            render_freq=0, save_data=False, save_freq=None, eval_mode=False, eval_video_log=False,
            need_plan=candidate, save_path=str(Path(out).resolve()),
        )
        module = importlib.import_module(f"envs.{task_name}")
        instance = getattr(module, task_name)()
        try:
            random.seed(episode.seed)
            with archived_model_catalog(module, episode) as restored_models:
                instance.setup_demo(now_ep_num=episode.episode, seed=episode.seed, **config)
            instance._nativerua_source_initial = _verify_source_initial(instance, episode)
            instance._nativerua_source_initial["restored_model_variants"] = restored_models
        except BaseException:
            try:
                self.close(instance)
            except Exception as close_error:
                print(f"Failed to close partial native scene: {close_error}", file=sys.stderr)
            raise
        return instance

    def close(self, task):
        task.close_env(clear_cache=False)


def _scene_info(task):
    return {key: _json_native(task.info[key]) for key in ("cluttered_table_info", "texture_info") if key in task.info}


def _position_error(a, b):
    return float(np.linalg.norm(np.asarray(a[:3]) - np.asarray(b[:3])))


def _rotation_error(a, b):
    dot = abs(float(np.dot(np.asarray(a[3:]), np.asarray(b[3:]))))
    return 2.0 * math.acos(min(1.0, dot))


def _max_delta(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Native evidence arrays differ in shape or contain non-finite values")
    return float(np.max(np.abs(a - b), initial=0))


def _verify_source_initial(task, episode):
    sample = {"left": _pose(episode.left_pose[0]), "right": _pose(episode.right_pose[0])}
    restored = _state(task)
    arm_positions = {arm: _position_error(restored[arm]["pose"], sample[arm]) for arm in ARMS}
    arm_rotations = {arm: _rotation_error(restored[arm]["pose"], sample[arm]) for arm in ARMS}
    recorded_grip = {"left": episode.left_gripper[0], "right": episode.right_gripper[0]}
    grip_errors = {arm: abs(restored[arm]["opening"] - float(recorded_grip[arm])) for arm in ARMS}
    if max(arm_positions.values()) > 0.01 or max(arm_rotations.values()) > 0.08 or max(grip_errors.values()) > 0.05:
        raise SceneMismatch(f"Archived starting robot state differs: {arm_positions=}, {arm_rotations=}, {grip_errors=}")
    scene_info = _scene_info(task)
    for key in scene_info:
        if key in episode.scene_info and scene_info[key] != episode.scene_info[key]:
            raise SceneMismatch(f"Restored {key} differs from the official scene metadata")
    head = task.cameras.get_config()[CAMERAS[0]]
    camera_errors = {key: _max_delta(head[key], getattr(episode, attr)) for key, attr in (
        ("intrinsic_cv", "head_intrinsic"), ("extrinsic_cv", "head_extrinsic"), ("cam2world_gl", "head_cam_to_world"),
    )}
    return {"ee_position_error_m": arm_positions, "ee_rotation_error_rad": arm_rotations,
            "gripper_opening_error": grip_errors, "archived_head_camera_max_abs_delta": camera_errors}


def _sapien_pose(pose):
    return _pose([*pose.p, *pose.q])


def initial_scene(task):
    """Return private scene evidence for the initial state equality check."""
    actors = [{"name": str(actor.get_name()), "pose": _sapien_pose(actor.get_pose())}
              for actor in task.scene.get_all_actors()]
    actors.sort(key=lambda item: (item["name"], *item["pose"][:3]))
    articulations = []
    for articulation in task.scene.get_all_articulations():
        articulations.append({
            "links": [str(link.get_name()) for link in articulation.get_links()],
            "pose": _sapien_pose(articulation.get_root_pose()),
            "qpos": _json_native(articulation.get_qpos()), "qvel": _json_native(articulation.get_qvel()),
        })
    articulations.sort(key=lambda item: (*item["links"], *item["pose"][:3]))
    return {
        "task": task.task_name, "scene_info": _scene_info(task), "state": _state(task),
        "actors": actors, "articulations": articulations,
        "cameras": _json_native({name: data for name, data in task.cameras.get_config().items() if name in CAMERAS}),
        "source_initial": getattr(task, "_nativerua_source_initial", None), "native_success": bool(task.check_success()),
    }


def compare_scenes(a, b):
    """Compare native signatures, accepting only numerical pose roundoff."""
    mismatches = []
    position, rotation, joint = [], [], []

    def compare_pose(name, old, new):
        p, r = _position_error(old, new), _rotation_error(old, new)
        position.append(p)
        rotation.append(r)
        if p > POSITION_TOLERANCE_M or r > ROTATION_TOLERANCE_RAD:
            mismatches.append(name)

    for key in ("task", "scene_info"):
        if a[key] != b[key]:
            mismatches.append(key)
    if a["native_success"] != b["native_success"]:
        mismatches.append("native_success_at_initialization")
    for arm in ARMS:
        old, new = a["state"][arm], b["state"][arm]
        compare_pose(f"arm:{arm}", old["pose"], new["pose"])
        if abs(old["opening"] - new["opening"]) > JOINT_TOLERANCE:
            mismatches.append(f"gripper:{arm}")
    for group, label in (("actors", "name"), ("articulations", "links")):
        if [row[label] for row in a[group]] != [row[label] for row in b[group]]:
            mismatches.append(f"{group}:identity")
            continue
        for index, (old, new) in enumerate(zip(a[group], b[group])):
            name = f"{group}:{index}:{old[label]}"
            compare_pose(name, old["pose"], new["pose"])
            for key in ("qpos", "qvel") if group == "articulations" else ():
                error = _max_delta(old[key], new[key])
                joint.append(error)
                if error > JOINT_TOLERANCE:
                    mismatches.append(f"{name}:{key}")
    if set(a["cameras"]) != set(CAMERAS) or set(b["cameras"]) != set(CAMERAS):
        mismatches.append("camera:identity")
    else:
        for name in CAMERAS:
            if any(_max_delta(a["cameras"][name][key], b["cameras"][name][key]) > POSITION_TOLERANCE_M
                   for key in ("intrinsic_cv", "extrinsic_cv", "cam2world_gl")):
                mismatches.append(f"camera:{name}")
    return {"ok": not mismatches, "mismatches": mismatches, "initial_native_success": a["native_success"],
            "max_position_error_m": max(position, default=0.0),
            "max_rotation_error_rad": max(rotation, default=0.0), "max_joint_delta": max(joint, default=0.0)}


def run_baseline(task, episode):
    """Replay only the official archived plans and retain measured public boundaries."""
    task.set_path_lst({"need_plan": False, "left_joint_path": episode.left_plans,
                       "right_joint_path": episode.right_plans})
    result, trace = record_baseline(task, task.play_once)
    expected = {"left": len(episode.left_plans), "right": len(episode.right_plans)}
    if trace["consumed_plans"] != expected:
        raise ValueError(f"Native baseline did not consume all archived plans: {trace['consumed_plans']} vs {expected}")
    labels = episode.scene_info.get("info")
    actual = result.get("info", {}) if isinstance(result, dict) else task.info.get("info", {})
    if labels is not None and _json_native(actual) != labels:
        raise SceneMismatch(f"Expert replay scene labels differ from archive: actual={actual}, archive={labels}")
    return trace, bool(task.plan_success and task.check_success())
