"""Replay the original controller actions to measure fidelity and calibrate policy poses."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from nativerua.adapters._common.arm import PANDA_SITE_TO_TOOL
from nativerua.adapters.libero.backend import _libero_paths, _module
from nativerua.adapters.libero.demonstration import read_start, resolve_assets


def public_poses(world_positions, world_rotations, world_from_base):
    base_from_world = np.linalg.inv(world_from_base)
    result = np.broadcast_to(np.eye(4), (len(world_positions), 4, 4)).copy()
    result[:, :3, 3] = world_positions @ base_from_world[:3, :3].T + base_from_world[:3, 3]
    result[:, :3, :3] = base_from_world[:3, :3] @ world_rotations @ PANDA_SITE_TO_TOOL
    return result


def baseline(pack, index):
    pack = Path(pack)
    with h5py.File(pack, "r") as data:
        suite, task, bddl = (str(data.attrs[k]) for k in ("suite", "task", "bddl"))
        ed = data[f"episodes/demo_{index}"]
        actions, recorded_states = ed["actions"][:], ed["states"][:]
        ee_pos, ee_ori = ed["ee_pos"][:], ed["ee_ori"][:]
        cfg = json.loads(data.attrs["env_args"])
        problem = json.loads(data.attrs["problem_info"])["problem_name"]
    state, xml, model_sha = read_start(pack, index, suite, bddl)
    get_path = _libero_paths()
    bddl_path = Path(get_path("bddl_files")) / suite / bddl
    if not bddl_path.is_file():
        raise FileNotFoundError(bddl_path)
    kwargs = dict(cfg["env_kwargs"])
    kwargs.update(bddl_file_name=str(bddl_path), has_renderer=False, has_offscreen_renderer=False,
                  use_camera_obs=False, ignore_done=True)
    env = _module("envs").TASK_MAPPING[problem](**kwargs)
    try:
        env.reset()
        env.reset_from_xml_string(resolve_assets(xml, get_path("assets")))
        env.sim.reset()
        env.sim.set_state_from_flattened(state)
        env.sim.forward()
        actual = env.sim.get_state().flatten().copy()
        if not np.array_equal(actual, state):
            raise ValueError("Baseline did not restore the demonstrated simulator state")
        if env._check_success():
            raise ValueError("Source starts in an already solved scene")
        site = int(env.robots[0].eef_site_id)
        body = int(env.sim.model.body_name2id("robot0_base"))
        frame = np.eye(4)
        frame[:3, 3] = env.sim.data.body_xpos[body]
        frame[:3, :3] = env.sim.data.body_xmat[body].reshape(3, 3)
        first_pos = env.sim.data.site_xpos[site].copy()
        first_rot = env.sim.data.site_xmat[site].reshape(3, 3).copy()
        start_pose = public_poses(first_pos[None], first_rot[None], frame)[0]
        positions, rotations, errors = [], [], []
        goal_positions, goal_rotations = [], []
        first_success = None
        for t, action in enumerate(actions):
            env.step(action)
            positions.append(env.sim.data.site_xpos[site].copy())
            rotations.append(env.sim.data.site_xmat[site].reshape(3, 3).copy())
            controller = env.robots[0].controller
            goal_positions.append(np.asarray(controller.goal_pos).copy())
            goal_rotations.append(np.asarray(controller.goal_ori).reshape(3, 3).copy())
            if t + 1 < len(recorded_states):
                errors.append(float(np.abs(env.sim.get_state().flatten() - recorded_states[t + 1]).max()))
            if first_success is None and env._check_success():
                first_success = t + 1
        suite_obj = _module("benchmark").get_benchmark_dict()[suite](task_order_index=0)
        ids = [i for i in range(suite_obj.get_num_tasks()) if suite_obj.get_task(i).bddl_file == bddl]
        if len(ids) != 1:
            raise ValueError(f"Ambiguous BDDL registry match for {suite}/{bddl}")
        raw_poses = public_poses(np.asarray(positions), np.asarray(rotations), frame)
        recorded_poses = public_poses(ee_pos, Rotation.from_rotvec(ee_ori).as_matrix(), frame)
        goals = public_poses(np.asarray(goal_positions), np.asarray(goal_rotations), frame)
        receipt = dict(suite=suite, task=task, task_index=ids[0], demo_index=index,
                       bddl=bddl, bddl_sha256=hashlib.sha256(bddl_path.read_bytes()).hexdigest(),
                       model_sha256=model_sha, frames=len(actions), native_success=first_success is not None,
                       first_success=first_success, state_step1_max_error=errors[0] if errors else None,
                       max_state_error=max(errors, default=0),
                       initial_state_sha256=hashlib.sha256(state.tobytes()).hexdigest(),
                       restored_state_sha256=hashlib.sha256(actual.tobytes()).hexdigest(),
                       initial_max_abs_error=0.0)
        return receipt, start_pose, recorded_poses, raw_poses, goals, actions[:, -1]
    finally:
        env.close()
