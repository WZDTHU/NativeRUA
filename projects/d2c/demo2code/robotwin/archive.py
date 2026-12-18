"""Record the official archived demonstration at its native control boundaries."""

from __future__ import annotations

import math
from contextlib import ExitStack

import numpy as np


ARMS = ("left", "right")
TRACE_SCHEMA = "nativerua.robotwin-demonstration-trace/v1"


def _vector(values, size):
    values = np.asarray(values, dtype=float).reshape(-1)
    if values.shape != (size,) or not np.isfinite(values).all():
        raise ValueError(f"Expected {size} finite values in native RoboTwin recording")
    return values


def _pose(values):
    pose = _vector(values, 7).copy()
    norm = np.linalg.norm(pose[3:])
    if abs(norm - 1.0) > 0.01:
        raise ValueError("Native RoboTwin endpose quaternion is not unit length")
    pose[3:] /= norm
    return pose.tolist()


def _opening(value):
    value = float(value)
    if not math.isfinite(value) or not -1e-6 <= value <= 1.0 + 1e-6:
        raise ValueError("RoboTwin gripper opening is outside [0, 1]")
    return min(1.0, max(0.0, value))


def _constraints(value):
    return None if value is None else _vector(value, 6).tolist()


def _state(task):
    return {
        arm: {
            "pose": _pose(task.get_arm_pose(arm)),
            "opening": _opening(getattr(task.robot, f"get_{arm}_gripper_val")()),
        }
        for arm in ARMS
    }


def _same_state(previous, current):
    for arm in ARMS:
        old, new = previous[arm], current[arm]
        if not np.allclose(old["pose"][:3], new["pose"][:3], atol=1e-7, rtol=0):
            return False
        if abs(float(np.dot(old["pose"][3:], new["pose"][3:]))) < 1.0 - 1e-10:
            return False
        if abs(old["opening"] - new["opening"]) > 1e-7:
            return False
    return True


def _replace_method(stack, task, name, factory):
    original = getattr(task, name)
    if name in vars(task):
        stack.callback(setattr, task, name, vars(task)[name])
    else:
        stack.callback(delattr, task, name)
    setattr(task, name, factory(original))


def record_baseline(task, play_callable):
    """Replay archived plans and capture observed public robot control boundaries.

    Call after ``set_path_lst`` with ``need_plan=False``. All recording hooks are
    scoped to this simulator instance and removed before returning. Archive
    pose placeholders and task object state are excluded from the trace.
    """
    if task.need_plan:
        raise ValueError("Baseline recorder expects set_path_lst with need_plan=False")
    timestep = float(task.scene.get_timestep())
    if not math.isfinite(timestep) or timestep <= 0:
        raise ValueError("Invalid native physics timestep")
    initial = _state(task)
    counts_before = {arm: getattr(task, f"{arm}_cnt") for arm in ARMS}
    stages = []
    pending = {}
    failed = []

    def check_boundary(before):
        previous = stages[-1]["after"] if stages else initial
        if not _same_state(previous, before):
            raise ValueError("Native expert changed the robot outside recorded controls")

    def replayed_plan(arm, index):
        plan = getattr(task, f"{arm}_joint_path")[index]
        if plan["status"] == "Success":
            return plan
        failed.append({"arm": arm, "archive_index": index, "status": str(plan["status"]), "after_stage": len(stages)})
        return None

    def single(arm):
        def decorate(original):
            def wrapped(pose, constraint_pose=None, *args, **kwargs):
                count = f"{arm}_cnt"
                index = getattr(task, count)
                planned = original(pose, constraint_pose, *args, **kwargs)
                if getattr(task, count) == index + 1:
                    archived = replayed_plan(arm, index)
                    if (planned is None) != (archived is None):
                        raise ValueError("Native planner return disagrees with archived plan outcome")
                if planned is not None:
                    pending[id(planned)] = _constraints(constraint_pose)
                return planned

            return wrapped

        return decorate

    def dense(original):
        def wrapped(control_seq, *args, **kwargs):
            before = _state(task)
            check_boundary(before)
            commands = {}
            steps = []
            for arm in ARMS:
                motion = control_seq[f"{arm}_arm"]
                gripper = control_seq[f"{arm}_gripper"]
                if motion is not None and gripper is not None:
                    raise ValueError("Native same-arm coordinated gripper and pose are unsupported")
                if motion is not None:
                    if id(motion) not in pending:
                        raise ValueError("Native expert passed an untracked arm trajectory")
                    commands[arm] = {"type": "pose", "constraint_pose": pending.pop(id(motion))}
                    steps.append(len(motion["position"]))
                if gripper is not None:
                    commands[arm] = {"type": "gripper", "opening": _opening(gripper["result"][-1])}
                    steps.append(int(gripper["num_step"]))
            result = original(control_seq, *args, **kwargs)
            if commands:
                after = _state(task)
                for arm, command in commands.items():
                    if command["type"] == "pose":
                        command["pose"] = after[arm]["pose"]
                stages.append({"kind": "control", "commands": commands, "before": before,
                               "after": after, "steps": max(steps)})
            return result

        return wrapped

    def paired(original):
        def wrapped(left_target_pose, right_target_pose, left_constraint_pose=None,
                    right_constraint_pose=None, *args, **kwargs):
            before = _state(task)
            check_boundary(before)
            left_index, right_index = task.left_cnt, task.right_cnt
            result = original(left_target_pose, right_target_pose, left_constraint_pose,
                              right_constraint_pose, *args, **kwargs)
            if (task.left_cnt, task.right_cnt) == (left_index + 1, right_index + 1):
                after = _state(task)
                commands, steps = {}, []
                for arm, index, constraint in (("left", left_index, left_constraint_pose),
                                               ("right", right_index, right_constraint_pose)):
                    plan = replayed_plan(arm, index)
                    if plan is not None:
                        commands[arm] = {"type": "pose", "pose": after[arm]["pose"],
                                         "constraint_pose": _constraints(constraint)}
                        steps.append(len(plan["position"]))
                if commands:
                    stages.append({"kind": "control", "commands": commands, "before": before,
                                   "after": after, "steps": max(steps)})
            return result

        return wrapped

    def delay(original):
        def wrapped(*args, **kwargs):
            index = len(stages)
            result = original(*args, **kwargs)
            held = stages[index:]
            if held:
                for stage in held:
                    for arm, action in stage.get("commands", {}).items():
                        if action["type"] != "gripper" or abs(action["opening"] - stage["before"][arm]["opening"]) > 1e-6:
                            raise ValueError("Native delay changed a gripper target")
                steps = sum(stage["steps"] for stage in held)
                stages[index:] = [{"kind": "wait", "steps": steps, "seconds": steps * timestep,
                                   "before": held[0]["before"], "after": held[-1]["after"]}]
            return result

        return wrapped

    with ExitStack() as stack:
        _replace_method(stack, task, "left_move_to_pose", single("left"))
        _replace_method(stack, task, "right_move_to_pose", single("right"))
        _replace_method(stack, task, "take_dense_action", dense)
        _replace_method(stack, task, "together_move_to_pose", paired)
        _replace_method(stack, task, "delay", delay)
        result = play_callable()

    final = _state(task)
    check_boundary(final)
    counts = {arm: getattr(task, f"{arm}_cnt") - counts_before[arm] for arm in ARMS}
    tracked = {arm: sum(stage.get("commands", {}).get(arm, {}).get("type") == "pose" for stage in stages)
                    + sum(attempt["arm"] == arm for attempt in failed) for arm in ARMS}
    if pending or counts != tracked:
        raise ValueError(f"Native plan consumption does not match recorded controls: {counts} vs {tracked}")
    return result, {"schema": TRACE_SCHEMA, "initial": initial, "final": final,
                    "timestep": timestep, "stages": stages, "consumed_plans": counts,
                    "failed_planner_attempts": failed}
