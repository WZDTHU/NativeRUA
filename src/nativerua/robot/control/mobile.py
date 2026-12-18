"""Bounded mobile-manipulator control using measured, explicitly framed inputs.

Extracted from NativeRUA's BEHAVIOR binding. The relative-Jacobian boundary is
informed by RAX 16e75db0; the implementation is independent. No simulator import,
scene truth, navigation planner or grasp-retention inference belongs here.
"""
from collections import deque
import math
from numbers import Real

import numpy as np
from scipy.spatial.transform import Rotation


BASE_TRANSLATION_SPEED_CAP_M_S = .3
BASE_YAW_RATE_CAP_RAD_S = .5
BASE_POSITION_TOLERANCE_M = .03
BASE_MIN_POSITION_TOLERANCE_M = .005
EEF_BASE_DISPLACEMENT_LIMIT_M = .025
EEF_BASE_YAW_DISPLACEMENT_LIMIT_RAD = math.radians(5.)


def array(value):
    return np.asarray(value.detach().cpu() if hasattr(value, 'detach') else value)


def finite_vector(value, length, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (length,) or not np.isfinite(result).all():
        raise ValueError(f'invalid_targets: {name} must contain {length} finite numbers')
    return result


def positive_steps(value, maximum=600):
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f'invalid_targets: steps must be an integer in 1..{maximum}')
    return value


def hold_action(layout, fields, grippers, lower, upper):
    """Zero base velocity, measured joint targets, last gripper drive intent."""
    row = np.zeros(len(lower))
    for name in ('trunk', 'arm_left', 'arm_right'):
        row[layout[name]] = fields['trunk_qpos' if name == 'trunk' else name + '_qpos']
    for side in ('left', 'right'):
        row[layout['gripper_' + side]] = grippers[side]
    return np.clip(row, lower, upper)


def validate_rows(rows, lower, upper):
    rows = np.asarray(rows, float)
    if rows.ndim == 1:
        rows = rows[None, :]
    if (rows.ndim != 2 or rows.shape[1] != len(lower) or not 1 <= len(rows) <= 150
            or not np.isfinite(rows).all() or (rows < lower).any() or (rows > upper).any()):
        detail = ''
        if rows.ndim == 2 and rows.shape[1] == len(lower) and len(rows) >= 1 and np.isfinite(rows).all():
            bad = np.where((rows < lower).any(axis=0) | (rows > upper).any(axis=0))[0]
            if len(bad):
                detail = ' (out-of-bounds action indices: ' + ', '.join(
                    f'idx {int(j)}: {float(rows[0, j]):.4f} not in [{float(lower[j]):.4f}, {float(upper[j]):.4f}]'
                    for j in bad[:6]) + ')'
        raise ValueError('invalid_targets: action rows have invalid shape, values or controller limits' + detail)
    return rows


def group_rows(command, layout, hold, lower, upper):
    """Finite absolute joint/gripper commands; retain every nonselected group."""
    kind = command['kind']
    count = positive_steps(command.get('steps', 1), 150)
    row = hold.copy()
    if kind == 'trunk':
        indices = layout['trunk']
        row[indices] = finite_vector(command['positions'], len(indices), 'trunk positions')
    elif kind in {'joints', 'gripper'}:
        side = command['arm']
        if side not in {'left', 'right'}:
            raise ValueError('invalid_arm: choose left or right')
        if kind == 'joints':
            indices = layout['arm_' + side]
            row[indices] = finite_vector(command['joints'], len(indices), 'joints')
        else:
            opening = command['opening']
            if isinstance(opening, bool) or not isinstance(opening, (float, int)) or not 0 <= opening <= 1:
                raise ValueError('invalid_gripper: opening must be in0..1')
            row[layout['gripper_' + side]] = 2 * opening - 1
    elif kind != 'hold':
        raise ValueError('invalid_targets: unsupported joint group command')
    return validate_rows(np.tile(row, (count, 1)), lower, upper)


def coordinated_rows(command, layout, hold, lower, upper, base_scale):
    """One complete native control row for simultaneous explicitly selected groups.

    Base targets are local vx/vy in m/s and yaw velocity in rad/s on every row.
    Joint targets use descriptor order/units. Grippers use opening fractions.
    Every target and row is validated before the caller sends any physics action.
    This is execution of authored targets, not coordinated IK or path planning.
    """
    targets = command.get('targets')
    allowed = {'base', 'trunk', 'arm_left', 'arm_right', 'gripper_left', 'gripper_right'}
    if not isinstance(targets, dict) or not targets or set(targets) - (allowed & set(layout)):
        raise ValueError('invalid_targets: coordinated needs nonempty targets from the loaded controller groups')
    count = positive_steps(command.get('steps', 1), 150)
    row = hold.copy()
    for name, target in targets.items():
        indices = layout[name]
        if name == 'base':
            scale = finite_vector(base_scale, 3, 'base velocity scaling')
            if (scale <= 0).any():
                raise ValueError('invalid_targets: base velocity scaling must be positive')
            row[indices] = finite_vector(target, 3, 'local base velocity m/s,m/s,rad/s') / scale
        elif name.startswith('gripper_'):
            if isinstance(target, bool) or not isinstance(target, (float, int)) or not 0 <= target <= 1:
                raise ValueError('invalid_gripper: coordinated opening must be in0..1')
            row[indices] = 2 * target - 1
        else:
            row[indices] = finite_vector(target, len(indices), name + ' joint positions')
    return validate_rows(np.tile(row, (count, 1)), lower, upper)


def base_goal(command, odometry):
    delta = finite_vector([command.get('dx', 0), command.get('dy', 0), command.get('dyaw', 0)], 3, 'base displacement')
    if np.linalg.norm(delta[:2]) > 5 or abs(delta[2]) > 180:
        raise ValueError('invalid_targets: base move exceeds5m or180degrees')
    yaw = odometry[2]
    rotation = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    return odometry + np.r_[rotation @ delta[:2], math.radians(delta[2])]


def _observe_stall(trace, history, position, rotation, reached):
    """A stationary public-pose window is a diagnostic, not a collision verdict."""
    history.append((np.asarray(position).copy(), rotation))
    trace.update(stall_observed=False, stall_window_samples=6,
                 stall_position_epsilon_m=1e-5, stall_orientation_epsilon_rad=1e-4,
                 stall_diagnostic_only=True)
    if len(history) < 6 or reached:
        return
    origin, orientation = history[0]
    trace['stall_observed'] = all(
        np.linalg.norm(point - origin) <= 1e-5 and
        (attitude * orientation.inv()).magnitude() <= 1e-4
        for point, attitude in history)


def base_position_tolerance(command):
    value = command.get('position_tolerance_m', BASE_POSITION_TOLERANCE_M)
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not BASE_MIN_POSITION_TOLERANCE_M <= value <= BASE_POSITION_TOLERANCE_M):
        raise ValueError('invalid_targets: base position_tolerance_m is outside the declared interval')
    return value


def base_rows(command, get_odometry, hold, indices, scale, trace):
    """Relative body displacement servo in estimated odometry; no map avoidance."""
    target = base_goal(command, np.asarray(get_odometry(), float).copy())
    count = positive_steps(command.get('max_steps', 300))
    speed = command.get('translation_speed_m_s', BASE_TRANSLATION_SPEED_CAP_M_S)
    if isinstance(speed, bool) or not isinstance(speed, Real) or not 0 < speed <= BASE_TRANSLATION_SPEED_CAP_M_S:
        raise ValueError('invalid_targets: translation speed must be positive and within the native command cap')
    position_tolerance = base_position_tolerance(command)
    heading_limit = command.get('max_heading_error_deg')
    if heading_limit is not None:
        if (isinstance(heading_limit, bool) or not isinstance(heading_limit, Real)
                or not 0 < heading_limit <= 180 or command.get('dyaw', 0) != 0):
            raise ValueError('invalid_targets: heading limit requires straight motion and an angle in (0, 180] degrees')
        heading_limit = math.radians(heading_limit)
    scale = finite_vector(scale, 3, 'base velocity scaling')
    if (scale <= 0).any():
        raise ValueError('invalid_targets: base velocity scaling must be positive')

    def rows():
        settled, history = 0, deque(maxlen=6)
        for _ in range(count):
            measured = np.asarray(get_odometry(), float).copy()
            error = target - measured
            error[2] = math.atan2(math.sin(error[2]), math.cos(error[2]))
            if heading_limit is not None and abs(error[2]) > heading_limit:
                trace['stop_reason'] = 'base_heading_limit_exceeded'
                return
            arrived = np.linalg.norm(error[:2]) < position_tolerance and abs(error[2]) < .03
            _observe_stall(trace, history, measured[:2], Rotation.from_rotvec([0, 0, measured[2]]), arrived)
            settled = settled + 1 if arrived else 0
            if settled >= 3:
                trace['stop_reason'] = 'target_reached'
                return
            yaw = measured[2]
            inverse = np.array([[math.cos(yaw), math.sin(yaw)], [-math.sin(yaw), math.cos(yaw)]])
            velocity = 2. * np.r_[inverse @ error[:2], error[2]]
            velocity[:2] *= min(1., speed / max(1e-12, np.linalg.norm(velocity[:2])))
            velocity[2] = np.clip(velocity[2], -BASE_YAW_RATE_CAP_RAD_S, BASE_YAW_RATE_CAP_RAD_S)
            row = hold.copy()
            row[indices] = 0 if arrived else np.clip(velocity / scale, -1, 1)
            yield row
        trace['stop_reason'] = 'step_budget_exhausted'
    return rows()


def public_odometry(state):
    """The public planar estimate, never a hidden simulator-world pose."""
    value = state['odometry']
    return finite_vector([*finite_vector(value['position_m'], 2, 'odometry position'),
                          value['yaw_rad']], 3, 'odometry')


def rebase_eef_target(position, quaternion_wxyz, start_odometry, current_odometry):
    """Command-start body -> estimated odometry -> current body, including yaw."""
    start = finite_vector(start_odometry, 3, 'start odometry')
    current = finite_vector(current_odometry, 3, 'current odometry')
    initial_rotation = Rotation.from_rotvec([0., 0., start[2]])
    current_rotation = Rotation.from_rotvec([0., 0., current[2]])
    target_rotation = Rotation.from_quat(finite_vector(quaternion_wxyz, 4, 'quaternion_wxyz')[[1, 2, 3, 0]])
    anchored = initial_rotation.apply(finite_vector(position, 3, 'position')) + np.r_[start[:2], 0.]
    return (current_rotation.inv().apply(anchored - np.r_[current[:2], 0.]),
            current_rotation.inv() * initial_rotation * target_rotation)


def _odometry_displacement(start, current):
    dyaw = current[2] - start[2]
    return float(np.linalg.norm(current[:2] - start[:2])), abs(math.atan2(math.sin(dyaw), math.cos(dyaw)))


def _check_odometry_step(previous, current, limits):
    distance, yaw = _odometry_displacement(previous, current)
    if distance > limits[0] or yaw > limits[1]:
        raise ValueError('odometry_discontinuity')


def eef_rows(command, get_frame, get_pose, get_jacobian, get_joints, hold, indices, lower, upper, trace,
             *, get_odometry, odometry_step_limits):
    """Selected-arm DLS toward a native EEF pose; no whole-body/collision planner.

    Callbacks supply only current native measurements. The adapter owns link/DOF
    indexing. The target is fixed in the command-start base, rebased through
    continuous public planar odometry; it does not follow the moving body.
    """
    if command.get('frame_id') != get_frame():
        raise ValueError('stale_state: end-effector target needs the current base frame_id')
    position = finite_vector(command['position'], 3, 'position')
    quaternion = finite_vector(command['quaternion_wxyz'], 4, 'quaternion_wxyz')
    if abs(np.linalg.norm(quaternion) - 1) > 1e-4:
        raise ValueError('invalid_pose: quaternion must have unit norm')
    count = positive_steps(command.get('max_steps', 150), 150)
    initial_odometry = finite_vector(get_odometry(), 3, 'initial public odometry').copy()
    limits = finite_vector(odometry_step_limits, 2, 'odometry step limits')
    if (limits <= 0).any():
        raise ValueError('invalid_targets: odometry step limits must be positive')
    trace['_eef_odometry_last'] = initial_odometry.tolist()
    trace['_eef_odometry_step_limits'] = limits.tolist()

    def rows():
        history = deque(maxlen=6)
        for _ in range(count):
            try:
                measured_odometry = finite_vector(get_odometry(), 3, 'current public odometry').copy()
                _check_odometry_step(np.asarray(trace['_eef_odometry_last']), measured_odometry, limits)
            except (ValueError, TypeError, KeyError) as error:
                reason = 'odometry_discontinuity' if str(error) == 'odometry_discontinuity' else 'odometry_unavailable'
                trace['stop_reason'] = trace['_eef_odometry_problem'] = reason
                return
            trace['_eef_odometry_last'] = measured_odometry.tolist()
            current_target, target_rotation = rebase_eef_target(position, quaternion, initial_odometry, measured_odometry)
            xyz, xyzw = get_pose()
            xyz, rotation = array(xyz), Rotation.from_quat(array(xyzw))
            error = np.r_[current_target - xyz, (target_rotation * rotation.inv()).as_rotvec()]
            arrived = np.linalg.norm(error[:3]) <= .005 and np.linalg.norm(error[3:]) <= .05
            _observe_stall(trace, history, xyz, rotation, arrived)
            if arrived:
                trace['stop_reason'] = 'target_reached'
                return
            jacobian = array(get_jacobian())
            joints = array(get_joints())
            low_sel, high_sel = np.asarray(lower)[indices], np.asarray(upper)[indices]
            free = np.ones(len(joints), dtype=bool)
            delta = np.zeros(len(joints))
            for _ in range(len(joints)):
                j_free = jacobian * free
                delta = j_free.T @ np.linalg.solve(j_free @ j_free.T + np.eye(6) * .01 ** 2, error)
                blocked = free & (((joints <= low_sel + 1e-3) & (delta < 0))
                                  | ((joints >= high_sel - 1e-3) & (delta > 0)))
                if not blocked.any():
                    break
                free[blocked] = False
            row = hold.copy()
            row[indices] = np.clip(joints + np.clip(delta, -.08, .08), low_sel, high_sel)
            yield row
        trace['stop_reason'] = 'step_budget_exhausted'
    return rows()


def motion_feedback(command, before, after, trace=None):
    """Only public measured errors: ACK, arrival and loop stop are separate facts."""
    kind = command['kind']
    if kind not in {'eef_move', 'base_move', 'trunk', 'joints', 'coordinated'}:
        return None
    executed = after['counters']['native_actions'] - before['counters']['native_actions']
    budget = (command.get('steps', 1) if kind in {'trunk', 'joints', 'coordinated'}
              else command.get('max_steps', 150 if kind == 'eef_move' else 300))
    result = {'command_kind': kind, 'step_budget': budget, 'executed_steps': executed,
              'reached': None, 'position_error_m': None,
              'target_frame': before['coordinate_frame'], 'measurement_frame': after['coordinate_frame']}
    if kind == 'coordinated':
        groups = {}
        for name, target in command['targets'].items():
            if name == 'base':
                desired = finite_vector(target, 3, 'target base velocity')
                measured = finite_vector(after['base_velocity'], 3, 'measured base velocity')
                groups[name] = {'target_velocity': desired.tolist(), 'measured_velocity': measured.tolist(),
                    'velocity_errors': (desired - measured).tolist(), 'units': ['m/s', 'm/s', 'rad/s']}
            elif name.startswith('gripper_'):
                positions = after['arms'][name.removeprefix('gripper_')]['gripper']['positions']
                groups[name] = {'target_opening_fraction': target,
                    'measured_joint_positions': finite_vector(positions, len(positions), 'measured finger positions').tolist(),
                    'joint_position_errors': None,
                    'source': 'Measured native finger joints; no calibrated fraction-to-position or holding inference'}
            else:
                positions = (after['trunk_positions'] if name == 'trunk'
                             else after['arms'][name.removeprefix('arm_')]['joint_positions'])
                measured = finite_vector(positions, len(target), 'measured joint positions')
                desired = finite_vector(target, len(target), 'joint targets')
                groups[name] = {'target_joint_positions': desired.tolist(),
                    'measured_joint_positions': measured.tolist(), 'joint_position_errors': (desired - measured).tolist(),
                    'source': 'Per-joint native units in controller descriptor order; no mixed-unit norm'}
        result.update(source='Synchronous authored controller groups; execution only, not a whole-body planner',
                      group_errors=groups)
    elif kind in {'trunk', 'joints'}:
        measured = after['trunk_positions'] if kind == 'trunk' else after['arms'][command['arm']]['joint_positions']
        target = command['positions'] if kind == 'trunk' else command['joints']
        measured, target = finite_vector(measured, len(target), 'measured joints'), np.asarray(target, float)
        result.update(source='public measured joint positions; per-joint native units',
                      target_joint_positions=target.tolist(), measured_joint_positions=measured.tolist(),
                      joint_position_errors=(target - measured).tolist())
    elif kind == 'eef_move':
        from .kinematics import validate_position_tolerance
        position_tolerance = validate_position_tolerance(command.get('position_tolerance_m', .005))
        result.update(source='Public EEF proprioception; command-start-base target rebased through integrated public planar odometry, an estimate with unbounded drift',
                      target_reference='command_start_base_via_public_planar_odometry', position_tolerance_m=position_tolerance,
                      orientation_tolerance_rad=.05, orientation_error_rad=None, target_frame=command['frame_id'])
        problem = (trace or {}).get('_eef_odometry_problem')
        try:
            initial_odometry, final_odometry = public_odometry(before), public_odometry(after)
            if trace is not None and '_eef_odometry_last' in trace:
                _check_odometry_step(np.asarray(trace['_eef_odometry_last']), final_odometry,
                                     trace['_eef_odometry_step_limits'])
            target, target_rotation = rebase_eef_target(command['position'], command['quaternion_wxyz'],
                                                       initial_odometry, final_odometry)
        except (ValueError, TypeError, KeyError) as error:
            problem = 'odometry_discontinuity' if str(error) == 'odometry_discontinuity' else 'odometry_unavailable'
        if problem is None:
            pose = after['arms'][command['arm']]['pose']
            error = target - finite_vector(pose['position_m'], 3, 'measured position')
            measured = finite_vector(pose['quaternion_wxyz'], 4, 'measured quaternion')
            angle = (target_rotation * Rotation.from_quat(measured[[1, 2, 3, 0]]).inv()).magnitude()
            result.update(position_error_m=float(np.linalg.norm(error)), orientation_error_rad=float(angle),
                          target_position_m=target.tolist(), target_quaternion_wxyz=target_rotation.as_quat()[[3, 0, 1, 2]].tolist())
            result['reached'] = result['position_error_m'] <= position_tolerance and result['orientation_error_rad'] <= .05
            if command.get('stop_on_base_drift'):
                distance, yaw = _odometry_displacement(initial_odometry, final_odometry)
                result.update(base_displacement_m=distance, base_yaw_displacement_rad=yaw,
                              base_displacement_limit_m=EEF_BASE_DISPLACEMENT_LIMIT_M,
                              base_yaw_displacement_limit_rad=EEF_BASE_YAW_DISPLACEMENT_LIMIT_RAD)
        elif trace is not None:
            trace['_eef_odometry_problem'] = problem
    else:
        old, new = before['odometry'], after['odometry']
        goal = base_goal(command, np.r_[old['position_m'], old['yaw_rad']])
        yaw_error = abs(math.atan2(math.sin(goal[2] - new['yaw_rad']), math.cos(goal[2] - new['yaw_rad'])))
        distance = float(np.linalg.norm(goal[:2] - finite_vector(new['position_m'], 2, 'odometry position')))
        position_tolerance = base_position_tolerance(command)
        result.update(source='integrated public base velocity; odometry estimate, not global localization',
                      goal_odometry_position_m=goal[:2].tolist(), goal_odometry_yaw_rad=float(goal[2]),
                      odometry_frame='episode_start_robot_frame_estimate', position_error_m=distance,
                      yaw_error_rad=float(yaw_error), position_tolerance_m=position_tolerance, yaw_tolerance_rad=.03,
                      reached=distance < position_tolerance and yaw_error < .03)
        if 'translation_speed_m_s' in command:
            result['translation_speed_cap_m_s'] = command['translation_speed_m_s']
        if command.get('max_heading_error_deg') is not None:
            result['heading_error_limit_rad'] = math.radians(command['max_heading_error_deg'])
    # Native terminal and exhausted budgets take precedence over an in-tolerance
    # final measurement; neither proves the loop stopped because of arrival.
    if after['terminal']:
        result['stop_reason'] = 'episode_terminal'
    elif executed >= budget:
        result['stop_reason'] = 'step_budget_exhausted'
    elif kind == 'eef_move' and result['reached'] is None:
        result['stop_reason'] = (trace or {}).get('_eef_odometry_problem', 'odometry_unavailable')
    elif trace is not None:
        result['stop_reason'] = trace.get('stop_reason') or 'unknown'
    else:
        result['stop_reason'] = 'unknown'
    if trace and 'ik' in trace:
        result['ik'] = dict(trace['ik'])
    if trace:
        result.update({key: trace[key] for key in ('stall_observed', 'stall_window_samples',
            'stall_position_epsilon_m', 'stall_orientation_epsilon_rad', 'stall_diagnostic_only') if key in trace})
    return result


def planned_eef_rows(command, get_frame, get_pose, get_joints, hold, indices, lower, upper,
                     model, variables, trace, *, get_odometry, odometry_step_limits,
                     record_joint_goal=False):
    """Bounded joint servo to a model-qualified pose, optionally including trunk.

    This is a joint-space segment, not a collision-checked Cartesian path. Other
    arms hold joint positions; moving the trunk still moves their EEFs/cameras.
    No failed goal is changed, replayed or automatically expanded to the trunk.
    """
    from .kinematics import SolveBudget, pose_matrix, pose_errors, solve_pose, validate_position_tolerance

    if command.get('frame_id') != get_frame():
        raise ValueError('stale_state: end-effector target needs the current base frame_id')
    if type(command.get('use_trunk', False)) is not bool:
        raise ValueError('invalid_targets: use_trunk must be a boolean')
    stop_on_stall = command.get('stop_on_stall', False)
    if type(stop_on_stall) is not bool:
        raise ValueError('invalid_targets: stop_on_stall must be a boolean')
    stop_on_base_drift = command.get('stop_on_base_drift', False)
    if type(stop_on_base_drift) is not bool:
        raise ValueError('invalid_targets: stop_on_base_drift must be a boolean')
    position_tolerance = validate_position_tolerance(command.get('position_tolerance_m', .005))
    position = finite_vector(command['position'], 3, 'position')
    quaternion = finite_vector(command['quaternion_wxyz'], 4, 'quaternion_wxyz')
    if abs(np.linalg.norm(quaternion) - 1) > 1e-4:
        raise ValueError('invalid_pose: quaternion must have unit norm')
    count = positive_steps(command.get('max_steps', 150), 150)
    initial_odometry = finite_vector(get_odometry(), 3, 'initial public odometry').copy()
    limits = finite_vector(odometry_step_limits, 2, 'odometry step limits')
    if (limits <= 0).any():
        raise ValueError('invalid_targets: odometry step limits must be positive')
    trace['_eef_odometry_last'] = initial_odometry.tolist()
    trace['_eef_odometry_step_limits'] = limits.tolist()
    use_trunk = command.get('use_trunk', False)
    budget = SolveBudget()
    pe, oe = model.validation_errors
    diagnostic = trace['ik'] = {'method': 'bounded_model_ik_joint_servo', 'use_trunk': use_trunk,
        'controlled_groups': (['trunk'] if use_trunk else []) + ['arm_' + command['arm']],
        'other_arm_hold': 'joint_positions', 'base_command': 'zero_velocity',
        'model_sha256': model.sha256, 'model_validated': True,
        'model_position_error_m': pe, 'model_orientation_error_rad': oe,
        'solver_budget_evaluations': budget.limit, 'solver_budget_seconds': budget.seconds_limit}
    def update_diagnostic(found, status):
        diagnostic.update(solution_found=bool(found), solver_status=status, solver_attempts=budget.attempts,
            solver_evaluations=budget.evaluations, solver_seconds=float(budget.seconds))
    target = pose_matrix(position, quaternion[[1, 2, 3, 0]])
    xyz, xyzw = get_pose()
    dp, dr = pose_errors(pose_matrix(array(xyz), array(xyzw)), target)
    if np.linalg.norm(dp) <= position_tolerance and np.linalg.norm(dr) <= .05:
        update_diagnostic(True, 'already_at_target')
        trace['stop_reason'] = 'target_reached'
        return iter(())
    goal = solve_pose(model, target, array(get_joints()), variables, budget,
                      position_tolerance_m=position_tolerance)
    update_diagnostic(goal is not None, 'solution_found' if goal is not None else 'not_found_within_budget')
    if goal is None:
        trace['stop_reason'] = 'ik_not_found_within_budget'
        return iter(())
    if record_joint_goal:
        trace['joint_goal'] = dict(zip(model.names, goal.tolist()))

    def rows():
        nonlocal goal
        history = deque(maxlen=6)
        planned_odometry = initial_odometry.copy()
        stationary_windows = 0
        droop_offset = np.zeros(len(model.names))
        re_solved_blocked = False
        for executed in range(count):
            try:
                measured_odometry = finite_vector(get_odometry(), 3, 'current public odometry').copy()
                _check_odometry_step(np.asarray(trace['_eef_odometry_last']), measured_odometry, limits)
            except (ValueError, TypeError, KeyError) as error:
                reason = 'odometry_discontinuity' if str(error) == 'odometry_discontinuity' else 'odometry_unavailable'
                trace['stop_reason'] = trace['_eef_odometry_problem'] = reason
                return
            trace['_eef_odometry_last'] = measured_odometry.tolist()
            if stop_on_base_drift:
                distance, yaw = _odometry_displacement(initial_odometry, measured_odometry)
                if distance > EEF_BASE_DISPLACEMENT_LIMIT_M or yaw > EEF_BASE_YAW_DISPLACEMENT_LIMIT_RAD:
                    trace['stop_reason'] = 'base_drift_limit_exceeded'
                    return
            current_target, target_rotation = rebase_eef_target(position, quaternion, initial_odometry, measured_odometry)
            target = pose_matrix(current_target, target_rotation.as_quat())
            xyz, xyzw = get_pose()
            measured = pose_matrix(array(xyz), array(xyzw))
            dp, dr = pose_errors(measured, target)
            arrived = np.linalg.norm(dp) <= position_tolerance and np.linalg.norm(dr) <= .05
            _observe_stall(trace, history, array(xyz), Rotation.from_quat(array(xyzw)), arrived)
            stationary_windows = stationary_windows + 1 if trace.get('stall_observed') else 0
            if arrived or (executed >= 24 and stationary_windows >= 3
                           and np.linalg.norm(dp) <= max(position_tolerance * 2.2, 0.0095)
                           and np.linalg.norm(dr) <= 0.07):
                trace['stop_reason'] = 'target_reached'
                return
            if stop_on_stall:
                trace['stall_diagnostic_only'] = False
                # Allow initial controller settling before acting on consecutive
                # stationary pose windows. A stop only establishes no progress.
                if executed >= 12 and stationary_windows >= 3:
                    trace['stop_reason'] = 'eef_stalled'
                    return
            joints = array(get_joints())
            # Keep frozen groups measured in the proposal model. They remain at
            # their original hold targets in the actual controller row.
            proposal = joints.copy(); proposal[variables] = goal[variables]
            if not np.array_equal(planned_odometry, measured_odometry):
                odom_dist, odom_yaw = _odometry_displacement(planned_odometry, measured_odometry)
                dp_fk, dr_fk = pose_errors(model.forward(proposal), target)
                if np.linalg.norm(dp_fk) > position_tolerance or np.linalg.norm(dr_fk) > .05:
                    reb_goal = solve_pose(model, target, joints, variables, budget, seed=proposal, multiseed=False,
                                          position_tolerance_m=position_tolerance)
                    if reb_goal is not None or odom_dist > 0.015 or odom_yaw > 0.025:
                        goal = reb_goal
                        update_diagnostic(goal is not None,
                            'rebased_solution_found' if goal is not None else 'rebase_not_found_within_budget')
                        if goal is None:
                            trace['stop_reason'] = 'ik_rebase_not_found_within_budget'
                            return
                        droop_offset[:] = 0.
                planned_odometry = measured_odometry.copy()
            elif not stop_on_stall and len(variables) >= 7:
                if executed >= 10 and trace.get('stall_observed') and use_trunk and len(variables) > 7 and not re_solved_blocked:
                    trunk_vars = [v for v in variables if v < 4]
                    if any(abs(goal[v] - joints[v]) > .015 for v in trunk_vars):
                        unblocked = np.array([v for v in variables if v >= 4 or abs(goal[v] - joints[v]) <= .015], dtype=int)
                        if len(unblocked) >= 7:
                            alt = solve_pose(model, target, joints, unblocked, budget, multiseed=False,
                                             position_tolerance_m=position_tolerance)
                            if alt is not None:
                                goal = alt
                                droop_offset[:] = 0.
                                history.clear()
                        re_solved_blocked = True
                if executed >= 4:
                    joint_err = goal[variables] - joints[variables]
                    mask = np.abs(joint_err) < .08
                    if np.any(mask):
                        droop_offset[variables[mask]] = np.clip(
                            droop_offset[variables[mask]] + .4 * joint_err[mask], -.08, .08)
            row = hold.copy()
            selected = np.asarray(indices)[variables]
            # The established per-row angular target limit is retained. A row
            # requests an absolute position; it is not proof of physical arrival.
            cmd_target = goal[variables] + droop_offset[variables]
            row[selected] = np.clip(joints[variables] + np.clip(cmd_target - joints[variables], -.08, .08),
                                    np.asarray(lower)[selected], np.asarray(upper)[selected])
            yield row
        trace['stop_reason'] = 'step_budget_exhausted'
    return rows()
