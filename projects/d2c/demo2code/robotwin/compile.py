"""Compile measured archive controls into existing NativeRUA RoboTwin Python cells."""

from __future__ import annotations

import argparse
import ast
import json
import math
from pathlib import Path

import numpy as np

from nativerua.adapters.robotwin.protocol import STEP_S, TABLE_TOP_Z
from nativerua.adapters.robotwin.rig import ROBOTWIN, finger_gap, rig_for
from nativerua.robot.control.chain import arm_chain, slide
from nativerua.robot.control.ik import lowest_z
from nativerua.robot.geometry import angle_between, angles_of, rotation_of, round_angles, slerp, wrap_deg


ARMS = ("left", "right")
PUBLIC_PATHS = {"line", "swing", "auto"}
ADJUST_BOTTLE_PHASES = (
    ("approach", "swing"), ("descend", "line"), ("grasp", None),
    ("lift", "line"), ("carry", "auto"), ("settle", "auto"),
)
TRANSLATION_ONLY_CONSTRAINT = (1, 1, 1, 0, 0, 0)


class UnsupportedDemonstration(ValueError):
    """The archived command cannot be represented by an unchanged public SDK."""

    def __init__(self, reason, *, stage=None):
        self.reason = reason
        self.stage = stage
        super().__init__(reason if stage is None else f"Archive stage {stage}: {reason}")


def _matrix(sample, arm):
    transform = np.asarray(sample["proprio"][arm]["flange"], dtype=float)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError(f"Expected finite measured {arm} link6 transform")
    rot = transform[:3, :3]
    if not np.allclose(rot.T @ rot, np.eye(3), atol=2e-5) or abs(np.linalg.det(rot) - 1.0) > 2e-5:
        raise ValueError(f"Expected proper orthogonal {arm} link6 rotation")
    return transform


def _opening(value):
    value = float(value)
    if not math.isfinite(value) or not -1e-6 <= value <= 1.0 + 1e-6:
        raise ValueError("Native gripper opening is outside [0,1]")
    return min(1.0, max(0.0, value))


def _rounded(values, precision=4):
    return tuple(round(float(value), precision) for value in values)


def _pose_angles(rotation):
    """Preserve accepted stock commands and recover formerly rejected rotations."""
    angles = angles_of(rotation)
    error = math.degrees(angle_between(rotation, rotation_of(*angles)))
    if error <= 1.1:
        return angles, error

    # The stock display helper folds yaw and roll near vertical even when
    # they are distinguishable. Invert Rz(90 + yaw) @ Ry(pitch) @ Rx(roll).
    horizontal = math.hypot(rotation[0, 0], rotation[1, 0])
    pitch = math.atan2(-rotation[2, 0], horizontal)
    if horizontal <= math.ulp(1.0):
        yaw = math.atan2(-rotation[1, 1], -rotation[0, 1])
        roll = 0.0
    else:
        azimuth = math.atan2(rotation[1, 0], rotation[0, 0])
        yaw = azimuth - math.pi / 2
        sin_azimuth, cos_azimuth = math.sin(azimuth), math.cos(azimuth)
        # After undoing azimuth, row 1 gives cos(roll), -sin(roll) without
        # dividing by cos(pitch).
        roll = math.atan2(sin_azimuth * rotation[0, 2] - cos_azimuth * rotation[1, 2],
                          cos_azimuth * rotation[1, 1] - sin_azimuth * rotation[0, 1])
    angles = round_angles(math.degrees(pitch), wrap_deg(math.degrees(yaw)), wrap_deg(math.degrees(roll)))
    delta = rotation.T @ rotation_of(*angles)
    sine = 0.5 * math.hypot(delta[2, 1] - delta[1, 2], delta[0, 2] - delta[2, 0], delta[1, 0] - delta[0, 1])
    cosine = 0.5 * (float(np.trace(delta)) - 1.0)
    return angles, math.degrees(math.atan2(sine, cosine))


def _holding(sample, arm):
    proprio = sample["proprio"][arm]
    command = _opening(proprio.get("grip_command", sample["native"][arm]["opening"]))
    actual = float(proprio["gripper"])
    if not math.isfinite(actual):
        raise ValueError("Non-finite measured gripper reading")
    return command <= 0.05 and 0.008 < finger_gap(actual, True) < 0.085


def _motion_target(before, after, arm, chain, correction, rig):
    start = slide(_matrix(before, arm), rig.grasp_reach)
    actual = slide(_matrix(after, arm), rig.grasp_reach)
    reading = after["proprio"][arm]
    q = np.asarray(reading["target"], dtype=float)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError(f"Expected finite {arm} native commanded joint target")
    desired = slide(correction @ chain.flange(q), rig.grasp_reach)
    advance = actual[:3, 3] - start[:3, 3]
    lag = desired[:3, 3] - actual[:3, 3]
    lag_m = float(np.linalg.norm(lag))
    actual_motion_m = float(np.linalg.norm(advance))
    direction = float(lag @ advance)
    # A sustained drive target ahead of the achieved pose can be a source press.
    # Keep it only when the position miss is directional and not a wrist flip.
    contact = bool(0.008 <= lag_m <= 0.045 and actual_motion_m >= 0.006 and
                   direction >= 0.65 * lag_m * actual_motion_m and
                   angle_between(actual[:3, :3], desired[:3, :3]) < math.radians(10))
    return start, desired if contact else actual, contact, lag_m


def _pick_path(command, start, goal, holding, first_motion):
    if command.get("constraint_pose") is not None:
        return "line"
    turn = math.degrees(angle_between(start[:3, :3], goal[:3, :3]))
    if first_motion and not holding and turn > 50:
        return "swing"
    return "auto"


def _add_turn(turns, label, statements, source_stage=None, *, numbered=True, **metadata):
    code = "\n".join(statements)
    ast.parse(code)
    stage = f"{len(turns):03d}_{label}" if numbered else label
    turns.append({"stage": stage, "source_stage": source_stage, "code": code, **metadata})


def _guarded(*statements):
    return ["if ready:", "    ready = False", *("    " + statement for statement in statements)]


def _emit_motion(turns, arm, target, anchor, path, index, *, contact, holding, lag_m,
                 strategy, rig):
    if path not in PUBLIC_PATHS:
        raise ValueError(f"Unknown stock NativeRUA path {path!r}")
    goal = target.copy()
    required_z = lowest_z(goal[:3, :3], rig) + 0.0005
    z_delta = max(0.0, float(required_z - goal[2, 3]))
    # Match the original driver's limited tabletop correction. A deeply
    # unreachable archive motion must be graded as such by the real driver.
    adjustment = z_delta if z_delta <= 0.005 else 0.0
    goal[2, 3] += adjustment
    angles, error = _pose_angles(goal[:3, :3])
    pitch, yaw, roll = angles
    offset = _rounded(goal[:3, 3] - anchor)
    xyz = "(" + ", ".join(f"anchors[{arm!r}][{axis}] + {value!r}" for axis, value in enumerate(offset)) + ")"
    extra = ", contact=True" if contact else ", gentle=True" if holding else ""
    ready = "move.ok or (move.blocked and not move.dropped)" if contact else "move.ok"
    _add_turn(turns, f"move_{arm}", _guarded(
        f"move = robot.goto({arm!r}, {xyz}, pitch={pitch!r}, yaw={yaw!r}, roll={roll!r}, path={path!r}{extra})",
        "print(move)", f"ready = {ready}",
    ), index, operation="goto", arm=arm, relative_xyz_m=offset, pitch_yaw_roll_deg=angles,
        angle_roundtrip_error_deg=error, path=path, contact=contact, source_lag_m=lag_m,
        table_clearance_adjustment_m=adjustment, synchronization=strategy)


def _emit_gripper(turns, arm, goal, expected_holding, index, strategy):
    opening = "close" if goal == 0 else "open" if goal == 1 else round(goal, 6)
    _add_turn(turns, f"gripper_{arm}", _guarded(
        f"grip = robot.gripper({arm!r}, {opening!r})", "print(grip)",
        "ready = grip.holding is True" if expected_holding else "ready = True",
    ), index, operation="gripper", arm=arm, opening=goal, source_holding=expected_holding,
        synchronization=strategy)


def _paired_arms_coupled(motions, before):
    if set(motions) != set(ARMS) or not all(_holding(before, arm) for arm in ARMS):
        return False
    start = [motions[arm][0][:3, 3] for arm in ARMS]
    final = [motions[arm][1][:3, 3] for arm in ARMS]
    delta = [final[i] - start[i] for i in range(2)]
    travel = [float(np.linalg.norm(item)) for item in delta]
    sharing_motion = min(travel) > 0.015 and float(delta[0] @ delta[1]) > 0.8 * travel[0] * travel[1]
    separation = float(np.linalg.norm(start[0] - start[1]))
    return sharing_motion and separation < 0.42 and np.linalg.norm(delta[0] - delta[1]) < 0.04


def _interleaved(motions):
    displacement = max(float(np.linalg.norm(goal[:3, 3] - start[:3, 3]))
                       for start, goal, _, _ in motions.values())
    count = min(6, max(2, math.ceil(displacement / 0.03)))
    for index in range(1, count + 1):
        fraction = index / count
        for arm in ARMS:
            start, goal, contact, lag = motions[arm]
            waypoint = start.copy()
            waypoint[:3, 3] = start[:3, 3] + fraction * (goal[:3, 3] - start[:3, 3])
            waypoint[:3, :3] = slerp(start[:3, :3], goal[:3, :3], fraction)
            yield arm, waypoint, contact and index == count, lag


def _adjust_bottle_arm(stages):
    if len(stages) != len(ADJUST_BOTTLE_PHASES):
        return None
    arm = None
    for stage, (_, path) in zip(stages, ADJUST_BOTTLE_PHASES):
        commands = stage.get("commands", {})
        if stage.get("kind") != "control" or len(commands) != 1:
            return None
        selected, command = next(iter(commands.items()))
        if selected not in ARMS or arm not in (None, selected):
            return None
        arm = selected
        if path is None:
            if command.get("type") != "gripper" or _opening(command["opening"]) > 0.05:
                return None
        else:
            constraint = command.get("constraint_pose")
            if command.get("type") != "pose":
                return None
            if constraint is not None and (path != "line" or tuple(constraint) != TRANSLATION_ONLY_CONSTRAINT):
                return None
    return arm


def _compile_adjust_bottle(tcp, arm, reach):
    flange = _matrix(tcp["initial"], arm)
    anchor = flange[:3, 3] + reach * flange[:3, 0]
    turns = []
    _add_turn(turns, "observe", [
        "start = robot.state()", f"anchor = start.{arm}.at", "ready = True",
        "print(robot.task)", "print(start)",
    ], numbered=False)
    for index, ((stage, path), sample) in enumerate(zip(ADJUST_BOTTLE_PHASES, tcp["stages"]), start=1):
        if path is None:
            _add_turn(turns, stage, _guarded(
                f"grasp = robot.gripper({arm!r}, 'close')", "print(grasp)", "ready = grasp.holding is True",
            ), index, numbered=False, operation="gripper", arm=arm, opening=0.0,
                gate="grasp.holding is True")
            continue

        flange = _matrix(sample["after"], arm)
        point = flange[:3, 3] + reach * flange[:3, 0]
        offset = _rounded(point - anchor)
        angles, error = _pose_angles(flange[:3, :3])
        pitch, yaw, roll = angles
        xyz = "(" + ", ".join(f"anchor[{axis}] + {value!r}" for axis, value in enumerate(offset)) + ")"
        opening = ", grip='open'" if stage == "approach" else ""
        _add_turn(turns, stage, _guarded(
            f"target = {xyz}",
            f"move = robot.goto({arm!r}, target, pitch={pitch!r}, yaw={yaw!r}, roll={roll!r}, path={path!r}{opening})",
            "print(move)", "ready = move.ok",
        ), index, numbered=False, operation="goto", arm=arm, relative_xyz_m=offset,
            pitch_yaw_roll_deg=angles, angle_roundtrip_error_deg=error, path=path, gentle=False,
            grip="open" if opening else None, gate="move.ok")
    return turns


def _program(task, turns, measured, table_z, approximations, **metadata):
    program = "\n\n".join(f"# %%\n# Stage: {turn['stage']}\n{turn['code']}" for turn in turns) + "\n"
    ast.parse(program)
    return program, {"schema": "nativerua.robotwin-stock-public-program/v2", "task": task, "turns": turns,
                     "source_control_count": len(measured), "coordinate_evidence": "measured link6 plus stock grasp offset",
                     "grasp_reach_m": ROBOTWIN.grasp_reach, "table_top_m": table_z, "approximations": approximations,
                     **metadata}


def compile_candidate(trace, tcp, *, task, table_z=None):
    """Return (stock public candidate source, execution-plan metadata)."""
    measured = tcp["stages"]
    if not trace["stages"] or len(trace["stages"]) != len(measured):
        raise ValueError("Native controls and measured link6 stages must be nonempty and aligned")
    table_z = float(tcp.get("table_top_m", TABLE_TOP_Z) if table_z is None else table_z)
    if not math.isfinite(table_z):
        raise ValueError("Non-finite table height")
    rig = rig_for(task, table_z)
    if task == "adjust_bottle":
        arm = _adjust_bottle_arm(trace["stages"])
        if arm is not None:
            turns = _compile_adjust_bottle(tcp, arm, rig.grasp_reach)
            approximations = [{"source_stage": index, "arm": arm, "kind": "stock_line_for_native_pose_constraint"}
                              for index, stage in enumerate(trace["stages"], start=1)
                              if stage["commands"][arm].get("constraint_pose") is not None]
            return _program(task, turns, measured, table_z, approximations,
                            compiler_policy="adjust_bottle_verified_stock_reference",
                            active_arm=arm, reference_episode={"variant": "demo_clean", "episode": 0, "seed": 0},
                            anchor=f"robot.state().{arm}.at", relative_xyz_precision_m=0.0001)

    chains = {arm: arm_chain(arm, rig) for arm in ARMS}
    initial = tcp["initial"]
    anchors, corrections = {}, {}
    for arm in ARMS:
        flange = _matrix(initial, arm)
        anchors[arm] = slide(flange, rig.grasp_reach)[:3, 3]
        joints = np.asarray(initial["proprio"][arm]["joints"], dtype=float)
        if joints.shape != (6,) or not np.isfinite(joints).all():
            raise ValueError("Invalid measured initial robot joints")
        corrections[arm] = flange @ np.linalg.inv(chains[arm].flange(joints))

    turns, approximations, moved = [], [], set()
    _add_turn(turns, "observe", [
        "start = robot.state()",
        "anchors = {'left': start.left.at, 'right': start.right.at}",
        "ready = True", "print(robot.task)", "print(start)",
    ])
    for index, (stage, sample) in enumerate(zip(trace["stages"], measured), start=1):
        if stage["kind"] == "wait":
            seconds = float(stage["seconds"])
            if not math.isfinite(seconds) or seconds <= 0:
                raise UnsupportedDemonstration("invalid native hold duration", stage=index)
            steps = max(1, round(seconds / STEP_S))
            approximations.append({"source_stage": index, "kind": "hold_time_quantized",
                                   "native_seconds": seconds, "public_steps": steps})
            for offset in range(0, steps, 200):
                count = min(steps - offset, 200)
                _add_turn(turns, "wait", _guarded(f"print(robot.wait({count}))", "ready = True"), index,
                          operation="wait", public_steps=count)
            continue
        if stage["kind"] != "control":
            raise UnsupportedDemonstration(f"unknown control kind {stage['kind']!r}", stage=index)
        commands = stage["commands"]
        if not commands or any(arm not in ARMS for arm in commands):
            raise UnsupportedDemonstration("missing or unknown active arm", stage=index)
        if any(command.get("type") not in {"pose", "gripper"} for command in commands.values()):
            raise UnsupportedDemonstration("native action outside pose/gripper public primitives", stage=index)
        before, after = sample["before"], sample["after"]
        for arm, command in commands.items():
            if command.get("constraint_pose") is not None:
                approximations.append({"source_stage": index, "arm": arm,
                                       "kind": "stock_line_for_native_pose_constraint"})
        motions = {arm: _motion_target(before, after, arm, chains[arm], corrections[arm], rig)
                   for arm in ARMS if commands.get(arm, {}).get("type") == "pose"}
        if _paired_arms_coupled(motions, before):
            strategy = "interleaved_public_cartesian_waypoints"
            approximations.append({"source_stage": index, "kind": strategy})
            for arm, point, contact, lag in _interleaved(motions):
                _emit_motion(turns, arm, point, anchors[arm], "line", index, contact=contact, holding=True,
                             lag_m=lag, strategy=strategy, rig=rig)
                moved.add(arm)
            continue

        strategy = "single_arm"
        if len(commands) == 2:
            # Move before changing the other jaw. In particular, a source
            # simultaneous handoff must not open the donor before approach.
            strategy = "serialized_pose_before_gripper"
            approximations.append({"source_stage": index, "kind": strategy})
        for arm in ARMS:
            if arm in motions:
                start, goal, contact, lag = motions[arm]
                holding = _holding(before, arm)
                path = _pick_path(commands[arm], start, goal, holding, arm not in moved)
                _emit_motion(turns, arm, goal, anchors[arm], path, index, contact=contact, holding=holding,
                             lag_m=lag, strategy=strategy, rig=rig)
                moved.add(arm)
        for arm in ARMS:
            command = commands.get(arm, {})
            if command.get("type") == "gripper":
                _emit_gripper(turns, arm, _opening(command["opening"]), _holding(after, arm), index, strategy)
    if not moved:
        raise UnsupportedDemonstration("native trace performed no arm motion")
    metadata = {"compiler_policy": "generic_measured_stock_controls"}
    if task == "adjust_bottle":
        metadata["reference_pattern"] = "archived controls differ from the six-stage single-arm reference"
    return _program(task, turns, measured, table_z, approximations, **metadata)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--tcp", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    code, plan = compile_candidate(json.loads(args.trace.read_text()), json.loads(args.tcp.read_text()), task=args.task)
    with args.out.open("x", encoding="utf-8", newline="\n") as output:
        output.write(code)
    with args.out.with_suffix(".compile.json").open("x", encoding="utf-8") as output:
        json.dump(plan, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
