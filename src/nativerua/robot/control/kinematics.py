"""Robot-only URDF kinematics and bounded static pose proposals.

FK follows the incorporated NativeRUA chain convention (origin then local-axis
motion); its 0.12m/rad orientation weight is a heuristic, not robot calibration.
The loaded adapter supplies model text, native limits and robot-link frames.
No simulator, scene geometry, contact inference or execution belongs here.
"""
import hashlib
import math
from numbers import Real
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


POSITION_TOLERANCE_M = .005
MIN_POSITION_TOLERANCE_M = .0005
ORIENTATION_TOLERANCE_RAD = .05
ROTATION_LENGTH_M = .12
EEF_POSITION_TOLERANCE_CONTRACT = {
    'default': POSITION_TOLERANCE_M, 'min': MIN_POSITION_TOLERANCE_M,
    'max': POSITION_TOLERANCE_M, 'reference': 'measured_native_end_effector',
}


def validate_position_tolerance(value=POSITION_TOLERANCE_M):
    """Native EEF stopping criterion, not a physical/contact precision claim."""
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not MIN_POSITION_TOLERANCE_M <= value <= POSITION_TOLERANCE_M or not math.isfinite(value)):
        raise ValueError('invalid_targets: position_tolerance_m must be a finite number in [0.0005, 0.005]')
    return float(value)


def pose_matrix(position, quaternion_xyzw):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(np.asarray(quaternion_xyzw, float)).as_matrix()
    result[:3, 3] = position
    if not np.isfinite(result).all():
        raise ValueError('invalid_model_pose: nonfinite robot-link pose')
    return result


def pose_errors(current, target):
    difference = target[:3, 3] - current[:3, 3]
    rotation = Rotation.from_matrix(target[:3, :3] @ current[:3, :3].T).as_rotvec()
    return difference, rotation


class KinematicModel:
    """One complete base-to-declared-gripper chain, including fixed origins."""
    def __init__(self, text, base, declared_grippers, finger_links, native_limits):
        self.sha256 = hashlib.sha256(text.encode()).hexdigest()
        root = ET.fromstring(text)
        edges = {joint.find('child').get('link'): joint for joint in root.findall('joint')}
        if len(edges) != len(root.findall('joint')):
            raise ValueError('invalid_robot_model: multiple joint parents')
        def path(link):
            chain, seen = [], set()
            while link != base:
                if link in seen or link not in edges:
                    raise ValueError('invalid_robot_model: missing or cyclic base chain')
                seen.add(link)
                joint = edges[link]
                chain.insert(0, joint)
                link = joint.find('parent').get('link')
            return chain
        finger_ancestors = []
        for link in finger_links:
            chain = path(link)
            finger_ancestors.append({joint.find('parent').get('link') for joint in chain})
        candidates = [name for name in declared_grippers
                      if finger_ancestors and all(name in parents for parents in finger_ancestors)]
        if not candidates:
            raise ValueError('invalid_robot_model: no declared gripper ancestor of the fingers')
        depths = {name: len(path(name)) for name in candidates}
        deepest = max(depths.values())
        candidates = [name for name in candidates if depths[name] == deepest]
        if len(candidates) != 1:
            raise ValueError('invalid_robot_model: ambiguous declared gripper')
        self.tip = candidates[0]
        self.names, self.chain, lower, upper = [], [], [], []
        for joint in path(self.tip):
            element = joint.find('origin')
            fields = {} if element is None else element.attrib
            xyz = np.fromstring(fields.get('xyz', '0 0 0'), sep=' ')
            angles = np.fromstring(fields.get('rpy', '0 0 0'), sep=' ')
            if xyz.shape != (3,) or angles.shape != (3,) or not np.isfinite([xyz, angles]).all():
                raise ValueError('invalid_robot_model: invalid joint origin')
            origin = np.eye(4)
            origin[:3, :3] = Rotation.from_euler('xyz', angles).as_matrix()
            origin[:3, 3] = xyz
            if joint.get('type') == 'fixed':
                self.chain.append((None, origin, None))
                continue
            if joint.get('type') not in {'revolute', 'continuous'}:
                raise ValueError('invalid_robot_model: pose proposals require scalar angular joints')
            name = joint.get('name')
            if name not in native_limits or name in self.names:
                raise ValueError('invalid_robot_model: model/native joint names differ')
            axis = joint.find('axis')
            axis = np.fromstring('1 0 0' if axis is None else axis.get('xyz'), sep=' ')
            if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) == 0:
                raise ValueError('invalid_robot_model: invalid joint axis')
            axis /= np.linalg.norm(axis)
            limits = joint.find('limit')
            lo, hi = native_limits[name]
            if joint.get('type') == 'revolute':
                if limits is None:
                    raise ValueError('invalid_robot_model: missing angular joint limits')
                lo, hi = max(lo, float(limits.get('lower'))), min(hi, float(limits.get('upper')))
            if not np.isfinite([lo, hi]).all() or lo >= hi:
                raise ValueError('invalid_robot_model: no finite joint interval')
            self.chain.append((len(self.names), origin, axis))
            self.names.append(name); lower.append(lo); upper.append(hi)
        self.lower, self.upper = np.asarray(lower), np.asarray(upper)
        self.end_offset = None
        self.validation_errors = (None, None)

    def forward(self, joints, *, gripper_only=False):
        joints = np.asarray(joints, float)
        if joints.shape != (len(self.names),) or not np.isfinite(joints).all():
            raise ValueError('invalid_model_joints: incomplete or nonfinite joint vector')
        result = np.eye(4)
        for index, origin, axis in self.chain:
            result = result @ origin
            if index is not None:
                turn = np.eye(4)
                turn[:3, :3] = Rotation.from_rotvec(axis * joints[index]).as_matrix()
                result = result @ turn
        if gripper_only:
            return result
        if self.end_offset is None:
            raise ValueError('invalid_robot_model: native EEF frame has not been bound')
        return result @ self.end_offset

    def bind_native_frames(self, joints, measured_gripper, measured_eef):
        """Validate the unmodified base-to-gripper FK BEFORE deriving EEF offset."""
        difference, rotation = pose_errors(self.forward(joints, gripper_only=True), measured_gripper)
        pe, oe = float(np.linalg.norm(difference)), float(np.linalg.norm(rotation))
        if pe > .001 or oe > .01:
            raise ValueError(f'robot_model_mismatch: base-to-gripper FK error {pe:.6g}m/{oe:.6g}rad')
        offset = np.linalg.inv(measured_gripper) @ measured_eef
        if self.end_offset is not None:
            dp, dr = pose_errors(self.end_offset, offset)
            if np.linalg.norm(dp) > .001 or np.linalg.norm(dr) > .01:
                raise ValueError('robot_model_mismatch: native EEF fixed frame changed')
        else:
            self.end_offset = offset
        self.validation_errors = pe, oe


class SolveBudget:
    """Shared numerical budget; simulator stepping time is never charged here."""
    def __init__(self, evaluations=16000, seconds=10.):
        self.limit, self.seconds_limit = evaluations, seconds
        self.evaluations = self.attempts = 0
        self.seconds = 0.


class _BudgetStop(Exception):
    pass


def _solve_pose_core(model, target, measured, variables, budget, *, seed=None, multiseed=True,
                     position_tolerance_m=POSITION_TOLERANCE_M):
    lower, upper = model.lower[variables].copy(), model.upper[variables].copy()
    is_r1pro_torso = (
        len(model.names) >= 4
        and model.names[:4] == ['torso_joint1', 'torso_joint2', 'torso_joint3', 'torso_joint4']
    )
    if is_r1pro_torso:
        # Clamp R1Pro torso search range to the stable forward-knee JoyLo envelope
        # so whole-body IK never proposes a backward-leaning torso_joint1 < 0.35 rad
        # that collapses under uncompensated gravity.
        safe_lo = (0.35, -2.55, -1.05, -0.85)
        safe_hi = (1.65, -0.30, 0.35, 0.85)
        for idx, var in enumerate(variables):
            if 0 <= int(var) < 4:
                lo_c = max(float(lower[idx]), safe_lo[int(var)])
                hi_c = min(float(upper[idx]), safe_hi[int(var)])
                if lo_c < hi_c:
                    lower[idx], upper[idx] = lo_c, hi_c
    reference = measured[variables]
    current = reference if seed is None else np.asarray(seed, float)[variables]
    seeds = [np.clip(current, lower, upper)]
    if multiseed:
        if is_r1pro_torso and any(0 <= int(v) < 4 for v in variables):
            for canonical_torso in (
                (1.025, -1.45, -0.47, 0.0),
                (0.45, -0.40, 0.0, 0.0),
                (1.35, -1.95, -0.70, 0.0),
            ):
                s = current.copy()
                for idx, var in enumerate(variables):
                    if 0 <= int(var) < 4:
                        s[idx] = canonical_torso[int(var)]
                seeds.append(np.clip(s, lower, upper))
        seeds.append((lower + upper) / 2)
        rng = np.random.default_rng(271828)
        seeds.extend(rng.uniform(lower, upper) for _ in range(6))
    # Keep a reserve for later odometry rebasing within this same authored command.
    local_limit = min(budget.limit, budget.evaluations + (12000 if multiseed else 512))
    weights = np.array([3.0, 2.0, 1.5, 2.5] + [1.0] * (len(variables) - 4)) if len(variables) > 7 else 1.0
    candidates = []
    for initial in seeds:
        started = time.monotonic()
        if budget.evaluations >= local_limit or budget.seconds >= budget.seconds_limit:
            break
        budget.attempts += 1
        def residual(values):
            if budget.evaluations >= local_limit or budget.seconds + time.monotonic() - started >= budget.seconds_limit:
                raise _BudgetStop()
            budget.evaluations += 1
            joints = measured.copy(); joints[variables] = values
            dp, dr = pose_errors(model.forward(joints), target)
            return np.r_[dp, ROTATION_LENGTH_M * dr]
        try:
            result = least_squares(residual, initial, bounds=(lower, upper), method='trf',
                                   x_scale='jac', max_nfev=200 if multiseed else 40,
                                   ftol=1e-9, xtol=1e-9, gtol=1e-9)
            if (budget.evaluations >= local_limit
                    or budget.seconds + time.monotonic() - started >= budget.seconds_limit):
                break
            # Charge the final geometric qualification to the same solve budget,
            # not only scipy's finite-difference residual callbacks.
            budget.evaluations += 1
            joints = measured.copy(); joints[variables] = result.x
            dp, dr = pose_errors(model.forward(joints), target)
            if (np.isfinite(joints).all() and np.all(joints[variables] >= lower)
                    and np.all(joints[variables] <= upper)
                    and np.linalg.norm(dp) <= position_tolerance_m
                    and np.linalg.norm(dr) <= ORIENTATION_TOLERANCE_RAD):
                # Nearest among searched qualified candidates, not a global
                # optimum. A current-seeded one-row endpoint needs no broad hunt.
                candidates.append((float(np.linalg.norm((result.x - reference) * weights)), joints))
                if np.max(np.abs(result.x - reference)) <= .08:
                    break
        except _BudgetStop:
            break
        finally:
            budget.seconds += time.monotonic() - started
    return min(candidates, key=lambda item: item[0])[1] if candidates else None


def solve_pose(model, target, measured, variables, budget, *, seed=None, multiseed=True,
               position_tolerance_m=POSITION_TOLERANCE_M):
    """Bounded model IK, returning a qualified endpoint or None, never a motion."""
    position_tolerance_m = validate_position_tolerance(position_tolerance_m)
    measured = np.asarray(measured, float)
    variables = np.asarray(variables, int)
    if (measured.shape != (len(model.names),) or not np.isfinite(measured).all()
            or variables.ndim != 1 or not len(variables) or len(set(variables)) != len(variables)
            or np.any(variables < 0) or np.any(variables >= len(model.names))):
        raise ValueError('invalid_model_joints: invalid proposal variables')
    if multiseed and len(variables) > 7 and seed is None and budget.limit >= 1000:
        arm_vars = variables[4:]
        sol_arm = _solve_pose_core(model, target, measured, arm_vars, budget, multiseed=False,
                                   position_tolerance_m=position_tolerance_m)
        if sol_arm is not None and np.max(np.abs(sol_arm[arm_vars] - measured[arm_vars])) <= 0.6:
            return sol_arm
        upper_vars = variables[1:]
        sol_upper = _solve_pose_core(model, target, measured, upper_vars, budget, multiseed=False,
                                     position_tolerance_m=position_tolerance_m)
        if sol_upper is not None and np.max(np.abs(sol_upper[variables[1:4]] - measured[variables[1:4]])) <= 0.35:
            return sol_upper
    return _solve_pose_core(model, target, measured, variables, budget, seed=seed, multiseed=multiseed,
                            position_tolerance_m=position_tolerance_m)
