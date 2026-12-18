# Robot API categories

Capabilities follow the robot's devices, rather than the benchmark's name.
Arms, grippers and perception are shared by fixed-base and mobile robots.
Base and posture operations are available only when a loaded robot implements
their public contracts.

| Category | Public operation | Meaning |
|---|---|---|
| Manipulation | `api.arm(id).move_to(...)` | Declared calibrated grasp point; frame and angle convention required |
| Manipulation | `api.arm(id).move_eef(...)` | Declared native end effector; explicit frame and wxyz quaternion |
| Manipulation | `api.arm(id).gripper(...)` | Selected gripper opening; measured retention remains separate |
| Manipulation | `api.arm(id).set_joints(...)` | Selected arm's ordered native joints |
| Perception | `api.perception.find(text, camera=...)` | Select objects in an explicitly named camera; legacy `robot.find(cam, text)` stays unchanged |
| Perception | `api.perception.look/measure/...` | Available public sensors and geometry |
| Mobile base | `api.base.move_by(...)` | Relative body-frame odometry motion; not a navigation planner |
| Posture | `api.posture.set_joints(...)` | Declared trunk/posture joint group |
| Trunk-assisted EEF | `api.wholebody.move_eef(arm, ...)` | Explicitly permit trunk plus one arm for robot-only endpoint IK and finite joint execution; no collision/path guarantee |
| Coordinated execution | `api.wholebody.set_targets(...)` | Simultaneous declared base/trunk/arm/gripper targets; no planning or IK implied |

The optional facade wraps an existing public proxy and a public SDK descriptor.
It does not convert coordinates, substitute a TCP, infer supported operations
from a benchmark name, retry physical actions or upgrade an ACK to arrival.
`api = robot_api()` explicitly reads the public contract for LIBERO, RoboDojo or BEHAVIOR and returns the same categorized facade. It performs no physical action; existing cells that do not call it make no extra descriptor RPC. BEHAVIOR also exposes it through `robot.capabilities()`. Coordinated execution is available only when the loaded backend advertises its real group contracts. A descriptor snapshot becomes
invalid for frame-sensitive calls after an attempted base move.

Existing benchmark proxies retain their established flat `robot.goto`,
`robot.gripper`, `robot.look` and `robot.measure` paths and prompts. Their existing
calls are not routed through the new facade. Classification is opt-in, and a
backend needs an accurate public SDK descriptor before it gains a classified
operation. In particular, a native controller descriptor cannot grant the
calibrated-grasp-point `move_to` contract.

In the BEHAVIOR binding, `api.arm(id).move_eef(...)` holds trunk joint targets fixed;
`api.wholebody.move_eef(id, ...)` explicitly permits trunk assistance when its
contract is advertised. This selects one EEF goal, not two simultaneous EEF
goals or base navigation. The other arm holds joint positions, so its EEF and
body-mounted cameras can move with the trunk. Endpoint IK feasibility,
measured arrival, collision-free motion and task success are distinct facts.
Both BEHAVIOR EEF modes expose an optional advertised `position_tolerance_m`
from 0.0005 to 0.005 m; omission retains the 0.005 m default and the orientation
tolerance remains 0.05 rad. This bounds measured native-EEF arrival, not
calibrated fingertip/contact accuracy. `api.arm(id).geometry()` is an optional
zero-action read of current finger collision-sample bounds and pose-only
`T_eef_link` transforms in the declared native EEF frame. It is version-bound
robot evidence, not an RGB snapshot, pad TCP, metric inner gap or retention
certificate. Read it again after motion and check `available` before use.
BEHAVIOR pixel `measure((camera, (u, v)))` includes a marked image from the
measured snapshot in the next model turn. The numerical result is available
immediately, and the annotated image can be checked before the next motion.
The existing fixed-arm `move_to`/flat `goto` paths retain their calibrated TCP,
frame and angle conventions; they do not use this new BEHAVIOR controller.

For BEHAVIOR prompt conventions and interface notes, see [`prompts/behavior/`](../prompts/behavior/).
