Use advertised API capabilities. `robot` and `memory` are prebound objects, not importable modules.

```python
obs = robot.look('all')
api = robot.capabilities()
frame = obs['coordinate_frame']
print(api.describe())
```

**Arms & whole-body EEF control.**
- `api.arm('left' or 'right').move_eef(position, quaternion_wxyz, frame_id=frame, max_steps=n, position_tolerance_m=...)` (or flat `robot.eef_move(...)`) targets the named native EEF in metres in the current base frame. It is NOT a calibrated finger-pad/grasp TCP; `move_to` is unavailable.
- Read `s = robot.state()`: `s['arms'][arm]['pose']['position_m']`, `['quaternion_wxyz']`, and `['joint_positions']`. Quaternions are finite `[w, x, y, z]` with `|norm(q) - 1| <= 1e-4`, mapping EEF axes into the base (`+Z` outward from fingertips, `+Y` from left finger toward right finger). Choose orientation from measured pose/contact evidence and reread after base turns.
- Arm-only `move_eef` holds trunk joints. After a zero-action IK miss, recheck target and orientation; if trunk clearance supports the reach, explicitly call `api.wholebody.move_eef(arm, position, quaternion_wxyz, frame_id=frame, max_steps=n)` (or `robot.eef_move(..., use_trunk=True)`). Base stays zero, the other arm holds joint targets, and the trunk moves attached cameras/links. Both modes use bounded endpoint IK (`max_steps` defaults to 150, `position_tolerance_m` defaults to `0.005` m within `[0.0005, 0.005]` m, orientation tolerance `0.05` rad).
- `robot.eef_check(arm, position, quaternion_wxyz, frame_id=frame, use_trunk=..., position_tolerance_m=..., max_trunk_delta_rad=...)` runs a zero-action endpoint IK and trunk preview (`trunk_preview`) before moving.
- `api.arm(arm).geometry()` / `robot.hand_geometry(arm)` is a zero-action read returning `available`, `coordinate_frame`, `geometry_frame`, `eef_pose`, and finger link envelopes (`bounds_native_eef_m`, `T_eef_link`). Envelopes are not calibrated contact pads or retention guarantees; reread after motion.

**Other control.**
- `api.arm(arm).gripper(opening, steps=n)` / `robot.gripper(arm, opening, steps=n)`: opening fraction `0` closed to `1` open (not measured retention). `api.arm(arm).set_joints(positions, steps=n)` / `robot.joints(arm, positions, steps=n)` commands arm joints in declared order/units.
- `api.posture.set_joints(positions, steps=n)` / `robot.trunk(positions, steps=n)`: full 4-DoF trunk group. Save initial measured `trunk_positions`; never invent zero postures (zeros drive joints to 0 rad, not hold).
- `api.base.move_by(dx, dy, dyaw, frame_id=frame, max_steps=n, translation_speed_m_s=...)` / `robot.base_move(...)`: relative metres and degrees (`+X` forward, `+Y` left, positive yaw left). Bounded odometry control with no obstacle planner; check `base_motion_profile` caps and inspect feedback after each leg.
- `api.wholebody.set_targets(targets, frame_id=frame, steps=n)` / `robot.coordinated(...)`: synchronous joint/velocity targets across declared groups (not IK). `base` is per-row velocity `[vx, vy, wz]`; trunk/arm entries are absolute joint targets; grippers are opening fractions. Unspecified joints hold measured targets.
- Raw `robot.step(rows)` follows `robot.descriptor()` layout/limits (`0` in trunk/arm entries is NOT hold). `robot.hold(n)` / `robot.wait(n)` advances finite physics while holding measured joints and last gripper drive.
