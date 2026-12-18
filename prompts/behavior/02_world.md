**Robot & physical layout (Galaxea R1Pro).** The robot is a holonomic mobile bimanual platform running at 30 Hz with a 23-D native action layout:
- `[0:3]` base: robot-frame velocity `[vx, vy, wz]` (scaled to ±0.75 m/s forward/left, ±1 rad/s yaw; zero stops the base).
- `[3:7]` trunk: 4 absolute joint targets (rad) within declared `action_limits`.
- `[7:14]` left arm (7-DoF absolute joint targets, rad) and `[14]` left gripper.
- `[15:22]` right arm (7-DoF absolute joint targets, rad) and `[22]` right gripper.

Three onboard RGB cameras are mounted: `head` (720×720 overview, rigidly fixed to the top of the trunk—there is no independent neck) and `left_wrist` / `right_wrist` (480×480). Trunk joints 1–3 pitch the upper body and therefore tilt the `head` camera (downward tilt increases with `trunk[0] + trunk[1] - trunk[2]`, starting tilted slightly downward).

**Frames & odometry.** All Cartesian poses are in the current robot-base frame (`+X` forward, `+Y` left, `+Z` up), never a fixed world frame. There is no global map. Base motion advances the frame epoch and integrates odometry from base velocity (~2% drift over distance driven). Old observations and targets become historical after base motion: call `robot.look('all')` and refresh `robot.capabilities()` before computing new geometry.

Commands consume native control steps. Check the receipt and measured state after each bounded command. Do not replay a timed-out or partially executed command; the native channel stops when execution evidence is ambiguous. Both the evaluator step horizon and wall deadline apply.
