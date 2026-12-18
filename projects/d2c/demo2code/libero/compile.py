"""Turn a contact-sensitive Cartesian trace into executable single-arm SDK cells."""
from __future__ import annotations

import ast

import numpy as np
from scipy.spatial.transform import Rotation

from nativerua.adapters._common.pose import angles_of


def turn_limit(suite):
    return 15 if suite == "libero_10" else 10


def motion_cells(phases, budget):
    """Preserve grip boundaries where possible, merging adjacent short blocks to fit."""
    blocks = [commands[i:i + 4] for commands in phases for i in range(0, len(commands), 4)]
    while len(blocks) > budget:
        join = min(range(len(blocks) - 1),
                   key=lambda i: (blocks[i + 1][0].startswith("robot.gripper"), len(blocks[i]) + len(blocks[i + 1])))
        blocks[join:join + 2] = [blocks[join] + blocks[join + 1]]
    return ["\n".join([*block, "robot.look('agentview')"]) for block in blocks]


def keyframes(positions, rotations, first, last, pos_tol, angle_tol, geometric=False):
    """Keep the worst SE(3) interpolation error until every retained span fits."""
    keep = {first, last}
    pending = [(first, last)]
    while pending:
        a, b = pending.pop()
        if b <= a + 1:
            continue
        tau = np.arange(1, b - a)[:, None] / (b - a)
        if geometric:
            translation = np.linalg.norm(np.diff(positions[a:b + 1], axis=0), axis=1)
            turn_length = (rotations[a:b].inv() * rotations[a + 1:b + 1]).magnitude()
            length = np.cumsum(translation + .08 * turn_length)
            if length[-1] > 1e-8:
                tau = (length[:-1] / length[-1])[:, None]
        line = positions[a] + tau * (positions[b] - positions[a])
        turn = (rotations[a].inv() * rotations[b]).as_rotvec()
        expected = rotations[a] * Rotation.from_rotvec(tau * turn)
        position_error = np.linalg.norm(positions[a + 1:b] - line, axis=1)
        angle_error = (expected.inv() * rotations[a + 1:b]).magnitude()
        error = np.maximum(position_error / pos_tol, angle_error / np.deg2rad(angle_tol))
        peak = int(np.argmax(error))
        if error[peak] > 1:
            mid = a + 1 + peak
            keep.add(mid)
            pending.extend(((a, mid), (mid, b)))
    return sorted(keep)


def compile_candidate(start, trace, grip, *, dense=False, max_turns=10, settle=False,
                      simultaneous_grip=False, geometric=False, pos_tol=None, angle_tol=None,
                      hold_scale=1.0):
    poses = np.concatenate((start[None], trace))
    positions = poses[:, :3, 3]
    rotations = Rotation.from_matrix(poses[:, :3, :3])
    # Each action ends at pose t+1. Cut a segment before a new gripper command.
    closed = np.asarray(grip) > 0
    changes = (1 + np.flatnonzero(closed[1:] != closed[:-1])).tolist()
    boundaries = [0, *changes, len(grip)]
    phases = []
    plan = []
    for first, last in zip(boundaries, boundaries[1:]):
        selected = keyframes(positions, rotations, first, last,
                             pos_tol or (.009 if dense else .018),
                             angle_tol or (5.0 if dense else 10.0), geometric)
        mode = "close" if closed[first] else "open"
        commands = []
        if first and not simultaneous_grip:
            commands.append(f"robot.gripper('{mode}')")
        for a, b in zip(selected, selected[1:]):
            distance = np.linalg.norm(positions[b] - positions[a])
            angle = (rotations[a].inv() * rotations[b]).magnitude()
            if distance < .002 and angle < np.deg2rad(2):
                wait = round(min(35, b - a) * hold_scale)
                if b - a >= 4 and wait > 0:
                    commands.append(f"robot.wait({wait})")
                continue
            xyz = ", ".join(f"{q:.4f}" for q in positions[b])
            pitch, yaw, roll = angles_of(poses[b, :3, :3])
            commands.append(f"robot.goto(({xyz}), pitch={pitch:.2f}, yaw={yaw:.2f}, "
                            f"roll={roll:.2f}, grip='{mode}')")
        if first and simultaneous_grip and not any(c.startswith("robot.goto(") for c in commands):
            commands.insert(0, f"robot.gripper('{mode}')")
        plan.append(dict(start=int(first), end=int(last), grip=mode, keyframes=selected))
        phases.append(commands)
    if settle and phases:
        phases[-1].append("robot.wait(12)")
    cells = ["robot.state()\nrobot.look('agentview')", *motion_cells(phases, max_turns - 1)]
    script = "\n\n# %%\n".join(cells) + "\n"
    ast.parse(script)
    return script, plan
