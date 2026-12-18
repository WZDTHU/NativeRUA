"""BEHAVIOR-1K's installed evaluator behind the common native-process contract.

The official BatchedEvaluator owns instance loading, physics and metrics. The
process/episode boundary and public-proprio control design are informed by RAX
16e75db0; this module is independently implemented.
No simulator import occurs in the host harness or isolated actor.
"""
from __future__ import annotations

from copy import copy
import fcntl
import hashlib
import json
import math
import os
import re
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from nativerua.robot.control.mobile import (array, finite_vector, positive_steps,
    hold_action, validate_rows, group_rows, coordinated_rows, base_rows as mobile_base_rows,
    planned_eef_rows, motion_feedback,
    BASE_TRANSLATION_SPEED_CAP_M_S, BASE_YAW_RATE_CAP_RAD_S,
    BASE_POSITION_TOLERANCE_M, BASE_MIN_POSITION_TOLERANCE_M)
from nativerua.robot.control.kinematics import (KinematicModel, pose_matrix, validate_position_tolerance,
    EEF_POSITION_TOLERANCE_CONTRACT)


_JOINT_POSITION_UNITS = {'RevoluteJoint': 'rad', 'PrismaticJoint': 'm'}


def write_new(path, value):
    """A durable new record; identities never replace earlier evidence."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def acquire_app_cache(cache_root, gpu_uuid):
    """Own one NativeRUA cache namespace until the native app has stopped.

    Nonblocking flock avoids queuing a second simulator against the same cache.
    These are NativeRUA-owned files; no existing Isaac/OmniGibson cache is adopted.
    """
    if not isinstance(gpu_uuid, str) or not re.fullmatch(
            r'GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}', gpu_uuid):
        raise ValueError('An exact GPU UUID is required for the BEHAVIOR app cache')
    namespace = Path(cache_root).expanduser().resolve() / gpu_uuid.lower()
    namespace.mkdir(mode=0o700, parents=True, exist_ok=True)
    # A raw, close-on-exec fd intentionally survives object GC after failed
    # shutdown. Only successful shutdown or process exit releases ownership.
    handle = os.open(namespace / 'owner.lock', os.O_RDWR | os.O_CREAT | getattr(os, 'O_CLOEXEC', 0), 0o600)
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException as error:
        os.close(handle)
        if isinstance(error, BlockingIOError):
            raise RuntimeError('BEHAVIOR app cache is already owned by another native process') from error
        raise
    try:
        appdata = namespace / 'appdata'
        appdata.mkdir(mode=0o700, exist_ok=True)
    except BaseException:
        fcntl.flock(handle, fcntl.LOCK_UN)
        os.close(handle)
        raise
    return appdata, handle


def camera_transform(position, quaternion_xyzw):
    """Official camera prim axes -> optical CV axes, in the current robot base."""
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(quaternion_xyzw).as_matrix() @ np.diag([1., -1., -1.])
    result[:3, 3] = position
    return result


def json_metrics(value):
    """Preserve official metric fields; JSON has no infinity for a zero-step run."""
    if isinstance(value, dict):
        return {key: json_metrics(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_metrics(item) for item in value]
    if isinstance(value, np.generic):
        return json_metrics(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def public_task_instruction(task, source):
    """Use the installed challenge's public language instruction and official BDDL when available."""
    if task.get('instruction'):
        return task['instruction']
    name = task['name']
    fallback = name.replace('_', ' ')
    if not source:
        return fallback
    base_text = fallback
    catalog = Path(source) / 'docs/challenge/task_data.json'
    try:
        rows = json.loads(catalog.read_text(encoding='utf-8'))['tasks']
    except FileNotFoundError:
        rows = ()
    for row in rows:
        if row.get('id') == name:
            instruction = row.get('instruction')
            if isinstance(instruction, str) and instruction.strip():
                base_text = instruction
            break
    bddl_path = Path(source) / 'bddl3' / 'bddl' / 'activity_definitions' / name / 'problem0.bddl'
    try:
        if bddl_path.is_file():
            bddl_text = bddl_path.read_text(encoding='utf-8').strip()
            if bddl_text:
                return f"{base_text}\n\nOfficial BDDL task definition:\n{bddl_text}"
    except OSError:
        pass
    return base_text


class Backend:
    # Kit shutdown can terminate the interpreter before returning a normal RPC reply.
    shutdown_exits_process = True

    def __init__(self, spec, artifacts):
        self.spec = spec
        self.options = spec['backend']
        self.artifacts = Path(artifacts).resolve()
        self.artifacts.mkdir(parents=True, exist_ok=True)
        self.episode_id = spec['episode_id']
        self.depth_enabled = bool(self.options.get('depth', False))
        self.evaluator = None
        self._app_cache_lock = None
        self._app_cache_app_started = False
        self.version = self.actions = self.epoch = 0
        self.closed = self.terminal = False
        self.fault = self.final_result = None
        self.snapshot_number = 0
        self.requests = {}
        self.odometry = np.zeros(3)
        self.grippers = {'left': 1., 'right': 1.}
        try:
            self._start()
        except BaseException:
            import sys, traceback
            traceback.print_exc(file=sys.stderr)
            sys.stderr.flush()
            self.close()
            raise

    def _start(self):
        cpu_threads = self.options.get('cpu_threads', 8)
        if type(cpu_threads) is not int or cpu_threads < 1:
            raise ValueError('cpu_threads must be a positive integer')
        # CUDA remaps to logical0. Kit's renderer is independently selected by
        # the verified NVIDIA UUID/PCI map, with multi-GPU rendering disabled.
        from nativerua.adapters._common.graphics import configure
        graphics_env = dict(os.environ)
        if self.options.get('renderer_library_dirs'):
            graphics_env['LD_LIBRARY_PATH'] = os.pathsep.join([
                *self.options['renderer_library_dirs'], graphics_env.get('LD_LIBRARY_PATH', '')])
        proof = configure(graphics_env, self.options['gpu_uuid'])
        for key in ('VK_DRIVER_FILES', 'VK_ICD_FILENAMES', 'NATIVERUA_RENDERER_GPU_INDEX'):
            os.environ[key] = graphics_env[key]
        write_new(self.artifacts / 'renderer-binding.json', proof)
        os.environ['OMNIGIBSON_GPU_ID'] = '0'
        cache_root = self.options.get('cache_root', Path.home() / '.cache' / 'nativerua' / 'behavior')
        appdata, self._app_cache_lock = acquire_app_cache(cache_root, self.options['gpu_uuid'])
        os.environ['OMNIGIBSON_APPDATA_PATH'] = str(appdata)
        write_new(self.artifacts / 'app-cache.json', {
            'gpu_uuid': self.options['gpu_uuid'], 'appdata': str(appdata),
            'exclusive_owner': 'flock for this native app lifetime',
        })
        runtime = self.artifacts / 'xdg-runtime'
        runtime.mkdir(mode=0o700, exist_ok=False)
        os.environ['XDG_RUNTIME_DIR'] = str(runtime)
        import isaacsim
        original = isaacsim.SimulationApp
        renderer = proof['renderer_index']
        owner = self

        class SingleGpuApp(original):
            def __init__(self, launch_config=None, *args, **kwargs):
                config = dict(launch_config or {})
                config.update(active_gpu=renderer, physics_gpu=0, multi_gpu=False,
                              limit_cpu_threads=cpu_threads)
                write_new(owner.artifacts / 'app-launch.json', {
                    'active_gpu': renderer, 'physics_gpu': 0, 'multi_gpu': False,
                    'limit_cpu_threads': cpu_threads,
                    'source': 'installed isaacsim.SimulationApp launch configuration',
                })
                # Even a failed Kit constructor may have opened cache files.
                owner._app_cache_app_started = True
                super().__init__(config, *args, **kwargs)

        isaacsim.SimulationApp = SingleGpuApp
        import omnigibson as og
        from omnigibson.macros import gm
        from omegaconf import OmegaConf
        from omnigibson.eval.evaluator import BatchedEvaluator
        from omnigibson.eval.utils.eval_utils import DEFAULT_EVAL_SEED, seed_everything, PROPRIOCEPTION_INDICES
        self.og = og
        gm.HEADLESS = True
        gm.RENDER_VIEWER_CAMERA = False
        task = self.spec['task']['name']
        self.mode = self.spec.get('init', {}).get('mode', 'public_test')
        if self.mode not in {'train', 'public_test'}:
            raise ValueError('BEHAVIOR adapter supports train and public_test collections')
        seed = seed_everything(self.spec.get('init', {}).get('seed', DEFAULT_EVAL_SEED))
        cfg = OmegaConf.create({
            'env_wrapper': {'_target_': 'omnigibson.eval.wrappers.RGBDFullResWrapper'},
            'policy_name': 'local', 'model': {'_target_': 'omnigibson.eval.policies.LocalPolicy', 'action_dim': None},
            'headless': True, 'partial_scene_load': True, 'max_steps': None,
            'write_video': False, 'mode': self.mode, 'seed': seed,
            'num_envs': 1, 'task': {'name': task}, 'robot': None,
        })
        self.evaluator = BatchedEvaluator(cfg)
        self.instance = self.evaluator.instance_eval_states[0]
        self.robot = self.instance.env_accessor.robot
        self.layout = {name: array(self.robot.controller_action_idx[name]).astype(int)
                       for name in self.robot.controller_order}
        required = {'base', 'trunk', 'arm_left', 'arm_right', 'gripper_left', 'gripper_right'}
        if not required.issubset(self.layout) or len(self.layout['base']) != 3:
            raise ValueError('Unsupported BEHAVIOR controller contract')
        key = next(name for name in PROPRIOCEPTION_INDICES if name.lower() == self.robot.model.lower())
        self.proprio_indices = PROPRIOCEPTION_INDICES[key]
        self.dt = float(og.sim.get_sim_step_dt())
        self.physics_dt = float(og.sim.get_physics_dt())
        self.step_limit = int(self.evaluator.env.task._termination_conditions['timeout']._max_steps)
        self.lower, self.upper = np.full(self.robot.action_dim, -1.), np.full(self.robot.action_dim, 1.)
        # Official Robot.controller_joint_idx preserves controller DOF order.
        # Its indices refer to dof_names_ordered and the joint state/limit arrays.
        self.dofs = {name: array(indices).astype(int)
                     for name, indices in self.robot.controller_joint_idx.items()}
        for name in ('trunk', 'arm_left', 'arm_right'):
            self.lower[self.layout[name]] = array(self.robot.joint_lower_limits)[self.dofs[name]]
            self.upper[self.layout[name]] = array(self.robot.joint_upper_limits)[self.dofs[name]]
        # These are the exact default evaluator's configured velocity scalings.
        # Verify the file actually used by this installed evaluator, not a local copy.
        from omnigibson.eval.evaluator import DEFAULT_ROBOT_CONFIG_PATH
        robot_config = OmegaConf.load(DEFAULT_ROBOT_CONFIG_PATH)
        self.controller_types = {name: str(robot_config.controller_config[name].name) for name in self.layout}
        base = robot_config.controller_config.base
        if robot_config.action_normalize or str(base.name) != 'HolonomicBaseJointController':
            raise ValueError('Unsupported normalized/base controller profile')
        self.base_scale = np.asarray(base.command_output_limits[1], float)
        for name in ('trunk', 'arm_left', 'arm_right'):
            control = robot_config.controller_config[name]
            if str(control.name) != 'JointController' or control.use_delta_commands:
                raise ValueError('Position hold requires absolute joint controllers')

    def _controller_groups(self):
        names = self.robot.dof_names_ordered
        lower, upper = array(self.robot.joint_lower_limits), array(self.robot.joint_upper_limits)
        groups = {}
        for name in ('base', 'trunk', 'arm_left', 'arm_right', 'gripper_left', 'gripper_right'):
            indices, dofs = self.layout[name], self.dofs[name]
            joints = []
            for index in dofs:
                index = int(index)
                joint = self.robot.joints[names[index]]
                joints.append({'dof_index': index, 'name': str(names[index]),
                    'joint_type': joint.joint_type, 'position_unit': _JOINT_POSITION_UNITS.get(joint.joint_type),
                    'lower': float(lower[index]) if np.isfinite(lower[index]) else None,
                    'upper': float(upper[index]) if np.isfinite(upper[index]) else None})
            mode = ('absolute_joint_position' if name in ('trunk', 'arm_left', 'arm_right')
                    else 'normalized_local_planar_velocity' if name == 'base' else 'normalized_gripper_command')
            groups[name] = {'controller_type': self.controller_types[name], 'command_mode': mode,
                'action_indices': indices.tolist(), 'dof_indices': dofs.tolist(), 'joint_order': joints,
                'action_limits': {'lower': self.lower[indices].tolist(), 'upper': self.upper[indices].tolist()},
                'metadata_status': 'DOF order, names, JointPrim types and native position limits read from the loaded robot; '
                                   'position units inferred by recognized native type using joint_unit_contract; '
                                   'other types have null units; null limits are nonfinite'}
        return groups

    def describe(self):
        return {'benchmark': 'behavior', 'task': self.spec['task']['name'],
                'instruction': public_task_instruction(self.spec['task'], self.options.get('source')),
                'robot': self.robot.model, 'action_dim': int(self.robot.action_dim),
                'action_layout': {key: value.tolist() for key, value in self.layout.items()},
                'action_limits': {'lower': self.lower.tolist(), 'upper': self.upper.tolist()},
                'controller_groups': self._controller_groups(),
                'eef_position_tolerance_m': dict(EEF_POSITION_TOLERANCE_CONTRACT),
                'eef_accepts_stop_on_stall': True,
                'eef_accepts_stop_on_base_drift': True,
                'eef_accepts_max_trunk_delta_rad': True,
                'joint_unit_contract': {
                    'source': 'inferred_from_native_joint_type_and_IsaacSim5.1_contract',
                    'mapping': dict(_JOINT_POSITION_UNITS),
                    'references': [
                        'https://docs.isaacsim.omniverse.nvidia.com/5.1.0/robot_simulation/articulation_controller.html',
                        'https://docs.isaacsim.omniverse.nvidia.com/5.1.0/py/api/structisaacsim_1_1asset_1_1importer_1_1urdf_1_1_urdf_limit.html'],
                },
                'control_hz': 1 / self.dt, 'step_limit': self.step_limit,
                'base_motion_profile': {
                    'control_hz': 1 / self.dt,
                    'translation_speed_norm_cap_m_s': BASE_TRANSLATION_SPEED_CAP_M_S,
                    'accepts_translation_speed_m_s': True,
                    'accepts_max_heading_error_deg': True,
                     'position_tolerance_m': {'reference': 'estimated_planar_odometry',
                                              'min': BASE_MIN_POSITION_TOLERANCE_M,
                                              'max': BASE_POSITION_TOLERANCE_M,
                                              'default': BASE_POSITION_TOLERANCE_M},
                    'yaw_rate_abs_cap_rad_s': BASE_YAW_RATE_CAP_RAD_S,
                    'native_velocity_output_upper_limits': self.base_scale.tolist(),
                    'native_velocity_units': ['m/s', 'm/s', 'rad/s'],
                    'source': 'Solver command caps; native positive-unit scaling from the loaded official '
                              'controller_config.base.command_output_limits[1]',
                    'interpretation': 'Command bounds only, not measured velocity or an arrival guarantee',
                },
                'cameras': list(self.evaluator.robot_camera_names),
                'operations': ['actions', 'hold', 'joints', 'trunk', 'gripper', 'base_move', 'eef_move',
                               'eef_move_trunk', 'eef_check', 'coordinated', 'hand_geometry', 'body_geometry'],
                'pose_convention': 'current robot-base frame, metres, quaternion_wxyz',
                'base_yaw_unit': 'degrees', 'max_action_rows': 150}

    def reset(self):
        if hasattr(self, 'start_time'):
            raise ValueError('One native process owns one BEHAVIOR episode')
        from omnigibson.eval.evaluator import resolve_instance_ids
        index = self.spec.get('init', {}).get('instance_index', 0)
        if type(index) is not int or index < 0:
            raise ValueError('instance_index must be a nonnegative integer')
        self.instance_id = resolve_instance_ids(self.spec['task']['name'], [index], mode=self.mode)[0]
        self.evaluator.load_batch({0: self.instance_id})
        self.start_time = float(self.og.sim.current_time)
        return {'descriptor': self.describe(), 'state': self.read_state(), 'snapshot': self.capture()}

    def _fields(self):
        vector = array(self.instance.obs[self.robot.name + '::proprio']).reshape(-1)
        if not np.isfinite(vector).all() or len(vector) != max(s.stop for s in self.proprio_indices.values()):
            raise RuntimeError('infrastructure_failure: invalid official proprioception')
        return vector, {name: vector[indices] for name, indices in self.proprio_indices.items()}

    def read_state(self, *, hand_geometry_arm=None, eef_target=None, body_geometry=False):
        if type(body_geometry) is not bool:
            raise ValueError('body_geometry must be a boolean')
        if hand_geometry_arm is not None and hand_geometry_arm not in ('left', 'right'):
            raise ValueError('invalid_arm: choose left or right')
        vector, fields = self._fields()
        elapsed = float(self.og.sim.current_time) - self.start_time
        arms = {}
        for side in ('left', 'right'):
            q = fields[f'eef_{side}_quat']
            arms[side] = {'pose': {'position_m': fields[f'eef_{side}_pos'].tolist(),
                                    'quaternion_wxyz': q[[3, 0, 1, 2]].tolist()},
                          'joint_positions': fields[f'arm_{side}_qpos'].tolist(),
                          'gripper': {'positions': fields[f'gripper_{side}_qpos'].tolist(),
                                      'command': self.grippers[side], 'holding': None}}
        state = {'episode_id': self.episode_id, 'state_version': self.version,
                'coordinate_frame': f'behavior-base-e{self.epoch}', 'frame_epoch': self.epoch,
                'sim_time_s': elapsed, 'physics_frame': round(elapsed / self.physics_dt),
                'counters': {'native_actions': self.actions, 'physics_substeps': round(elapsed / self.physics_dt)},
                'terminal': self.terminal, 'step_limit': self.step_limit, 'arms': arms,
                'proprio_vector': vector.tolist(), 'base_velocity': fields['base_qvel'].tolist(),
                'trunk_positions': fields['trunk_qpos'].tolist(),
                'odometry': {'position_m': self.odometry[:2].tolist(), 'yaw_rad': float(self.odometry[2]),
                             'source': 'integrated public base velocity; drift is unbounded'}}
        if hand_geometry_arm is not None:
            state['hand_geometry'] = self._hand_geometry(hand_geometry_arm, state)
        if body_geometry:
            state['body_geometry'] = self._body_geometry(state)
        if eef_target is not None:
            trace = {}
            # Building the rows solves the initial IK. Iterating them is only
            # needed for the live servo, which a state read must never run.
            use_trunk = eef_target.get('use_trunk', False)
            self._eef_rows(eef_target, trace, record_joint_goal=use_trunk)
            check = state['eef_check'] = {
                'solution_found': trace['ik']['solution_found'],
                'solver_status': trace['ik']['solver_status'],
            }
            if use_trunk and check['solution_found']:
                if check['solver_status'] == 'already_at_target':
                    check['trunk_target_rad'] = state['trunk_positions']
                else:
                    names = self.robot.dof_names_ordered
                    check['trunk_target_rad'] = [trace['joint_goal'][names[int(i)]] for i in self.dofs['trunk']]
        return state

    def _body_geometry(self, state):
        """Enclose current robot-only collision samples in the public base frame."""
        points = array(self.robot.collision_points_world)
        if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
                or points.dtype.kind not in 'fiu' or not np.isfinite(points).all()):
            raise ValueError('invalid_body_geometry: robot collision samples are malformed')
        base = pose_matrix(*[array(value) for value in self.robot.get_position_orientation()])
        local = (points - base[:3, 3]) @ base[:3, :3]
        return {'coordinate_frame': state['coordinate_frame'], 'state_version': state['state_version'],
                'episode_id': state['episode_id'], 'units': 'm',
                'source': 'loaded_robot_collision_boundary_samples',
                'bounds_base_m': {'min': local.min(axis=0).tolist(), 'max': local.max(axis=0).tolist()}}

    def _hand_geometry(self, side, state):
        """Read only declared robot fingers; no contact-pad or inner-gap inference.

        The official RigidPrim provider returns child collision-geometry hull
        samples (all points on hull failure), already scaled and placed in world.
        The bounds below are envelopes of those samples, not exact PhysX contact
        surfaces. This read does not render, advance physics or choose a contact.
        """
        if side not in ('left', 'right'):
            raise ValueError('invalid_arm: choose left or right')
        names = self.robot.finger_link_names.get(side, ())
        links = self.robot.finger_links.get(side, ())
        if (len(names) != 2 or len(links) != 2 or len(set(names)) != 2
                or any(not isinstance(name, str) or not name for name in names)):
            raise ValueError('unsupported_hand_geometry: two declared robot fingers are required')
        frame = self.robot.eef_link_names[side]
        if not isinstance(frame, str) or not frame:
            raise ValueError('invalid_hand_geometry: native EEF frame name is missing')
        pose = state['arms'][side]['pose']
        result = {'schema': 'nativerua.robot-hand-geometry/v1', 'available': True, 'arm': side,
            'episode_id': state['episode_id'], 'state_version': state['state_version'],
            'coordinate_frame': state['coordinate_frame'], 'geometry_frame': frame, 'units': 'm',
            'eef_pose': {'position_m': list(pose['position_m']), 'quaternion_wxyz': list(pose['quaternion_wxyz'])},
            'source': 'loaded_robot_collision_boundary_samples',
            'qualification': 'finger_collision_samples_not_contact_pads_or_inner_gap'}
        base = pose_matrix(*[array(value) for value in self.robot.get_position_orientation()])
        eef = base @ pose_matrix(pose['position_m'], np.asarray(pose['quaternion_wxyz'])[[1, 2, 3, 0]])
        inverse = np.linalg.inv(eef)
        fingers, samples, missing = [], [], []
        for name, link in zip(names, links):
            raw = link.collision_boundary_points_world
            if raw is None:
                missing.append(name)
                continue
            points = array(raw)
            if (points.ndim != 2 or points.shape[1] != 3 or points.dtype.kind not in 'fiu'
                    or not np.isfinite(points).all() or len(points) > 100000):
                raise ValueError('invalid_hand_geometry: malformed collision boundary samples')
            if not len(points):
                missing.append(name)
                continue
            # The provider has already applied mesh/link scales. Applying them
            # here again would distort contact clearance and finger dimensions.
            points = np.asarray(points, float) @ inverse[:3, :3].T + inverse[:3, 3]
            link_pose = pose_matrix(*[array(value) for value in link.get_position_orientation()])
            transform = inverse @ link_pose
            fingers.append({'link_name': name, 'point_count': len(points),
                'bounds_native_eef_m': {'min': points.min(axis=0).tolist(), 'max': points.max(axis=0).tolist()},
                'T_eef_link': transform.tolist()})
            samples.append({'link_name': name, 'points_native_eef_m': points.tolist(), 'T_eef_link': transform.tolist()})
        if missing:
            result.update(available=False, reason='missing_collision_boundary_points', missing_links=missing)
            return result
        identity = {'geometry': result, 'samples': samples,
                    'gripper_joint_positions': state['arms'][side]['gripper']['positions']}
        result['geometry_sample_sha256'] = hashlib.sha256(
            json.dumps(identity, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()).hexdigest()
        result['fingers'] = fingers
        return result

    def capture(self, cameras=None):
        from PIL import Image
        selected = list(cameras or self.evaluator.robot_camera_names)
        if not selected or set(selected) - self.evaluator.robot_camera_names.keys():
            raise ValueError('invalid_targets: unknown camera')
        before = float(self.og.sim.current_time)
        # Official terminal visual changes can lag rendering; never step physics
        # or the grader just to obtain a newer picture.
        for _ in range(3):
            self.og.sim.render()
        obs_list, _ = self.evaluator.env.get_obs()
        self.instance.obs = self.evaluator._preprocess_obs(obs_list[0], self.instance)
        flat = self.instance.obs
        poses = array(flat[self.robot.name + '::cam_rel_poses']).reshape(-1, 7)
        state = self.read_state()
        self.snapshot_number += 1
        snapshot = {key: state[key] for key in ('episode_id', 'state_version', 'coordinate_frame', 'sim_time_s', 'physics_frame')}
        snapshot.update(snapshot_id=f'{self.episode_id}-view-{self.snapshot_number:06d}', frames={})
        folder = self.artifacts / 'observations' / snapshot['snapshot_id']
        folder.mkdir(parents=True, exist_ok=False)
        roles = list(self.evaluator.robot_camera_names)
        for role in selected:
            key = self.evaluator.robot_camera_names[role]
            sensor = self.robot.sensors[key.split('::', 1)[1]]
            rgb = np.ascontiguousarray(array(flat[key + '::rgb'])[..., :3], dtype=np.uint8)
            h, w = rgb.shape[:2]
            rgb_path = folder / (role + '.png')
            Image.fromarray(rgb).save(rgb_path)
            focal = float(sensor.focal_length) * w / float(sensor.horizontal_aperture)
            pose = poses[roles.index(role)]
            frame_entry = {
                'rgb_path': str(rgb_path),
                'rgb_sha256': hashlib.sha256(rgb_path.read_bytes()).hexdigest(),
                'width': w, 'height': h,
                'K': [[focal, 0., w / 2], [0., focal, h / 2], [0., 0., 1.]],
                'T_episode_camera': camera_transform(pose[:3], pose[3:]).tolist(),
                'coordinate_frame': state['coordinate_frame'],
            }
            if getattr(self, 'depth_enabled', False):
                depth = np.asarray(array(flat[key + '::depth_linear']), dtype=np.float32).squeeze()
                if depth.shape != (h, w):
                    raise RuntimeError('infrastructure_failure: RGB-D shape mismatch')
                depth_path = folder / (role + '.npy')
                np.save(depth_path, depth, allow_pickle=False)
                frame_entry.update(
                    depth_path=str(depth_path),
                    depth_sha256=hashlib.sha256(depth_path.read_bytes()).hexdigest(),
                    depth_convention='metres along optical +Z',
                )
            snapshot['frames'][role] = frame_entry
        if float(self.og.sim.current_time) != before:
            raise RuntimeError('infrastructure_failure: observation advanced physics')
        write_new(folder / 'snapshot.json', snapshot)
        return snapshot

    def _hold(self):
        _, fields = self._fields()
        return hold_action(self.layout, fields, self.grippers, self.lower, self.upper)

    def _validate_rows(self, rows):
        return validate_rows(rows, self.lower, self.upper)

    def _rows(self, command, trace=None):
        kind = command['kind']
        if kind == 'actions':
            return self._validate_rows(command['actions'])
        if kind == 'coordinated':
            if command.get('frame_id') != f'behavior-base-e{self.epoch}':
                raise ValueError('stale_state: coordinated targets need the current base frame_id')
            return coordinated_rows(command, self.layout, self._hold(), self.lower, self.upper, self.base_scale)
        if kind in {'hold', 'joints', 'trunk', 'gripper'}:
            hold = self._hold()
            if kind == 'joints' and isinstance(command['joints'], (list, tuple)):
                targets = command['joints']
                if any(value is None for value in targets):
                    side = command['arm']
                    if side not in {'left', 'right'}:
                        raise ValueError('invalid_arm: choose left or right')
                    held = hold[self.layout['arm_' + side]]
                    if len(targets) != len(held):
                        raise ValueError('invalid_targets: joints must match the arm controller width')
                    command = {**command, 'joints': [
                        float(current) if value is None else value
                        for value, current in zip(targets, held)
                    ]}
                    if trace is not None:
                        trace['resolved_joint_command'] = command
            return group_rows(command, self.layout, hold, self.lower, self.upper)
        if kind == 'base_move':
            return self._base_rows(command, trace)
        if kind == 'eef_move':
            return self._eef_rows(command, trace)
        raise ValueError('invalid_targets: unsupported command kind')

    def _base_rows(self, command, trace=None):
        return mobile_base_rows(command, lambda: self.odometry, self._hold(),
            self.layout['base'], self.base_scale, trace if trace is not None else {})

    def _eef_model(self, side):
        """Bind only this loaded robot's declared model and robot-link frames."""
        models = getattr(self, '_eef_models', None)
        if models is None:
            models = self._eef_models = {}
        names = list(self.robot.dof_names_ordered)
        if side not in models:
            # Official Robot.urdf_path is a public dataset/definition property;
            # policy/spec data cannot substitute another robot model path.
            content = Path(self.robot.urdf_path).read_bytes().decode('utf-8')
            lower, upper = array(self.robot.joint_lower_limits), array(self.robot.joint_upper_limits)
            limits = {name: (float(lower[i]), float(upper[i])) for i, name in enumerate(names)}
            model = KinematicModel(content, self.robot.base_footprint_link_name,
                self.robot.gripper_link_names[side], self.robot.finger_link_names[side], limits)
            expected = [names[int(i)] for group in ('trunk', 'arm_' + side) for i in self.dofs[group]]
            if len(expected) != len(model.names) or set(expected) != set(model.names):
                raise ValueError('robot_model_mismatch: chain and loaded controller joint names differ')
            if any(self.robot.joints[name].joint_type != 'RevoluteJoint' for name in model.names):
                raise ValueError('unsupported_robot_model: EEF joint servo requires angular scalar joints')
            action_by_name = {names[int(dof)]: int(action)
                for group in ('trunk', 'arm_' + side)
                for dof, action in zip(self.dofs[group], self.layout[group])}
            binding = {'model': model, 'dofs': np.array([names.index(name) for name in model.names]),
                'actions': np.array([action_by_name[name] for name in model.names]),
                'arm_variables': np.array([model.names.index(names[int(i)]) for i in self.dofs['arm_' + side]])}
            models[side] = binding
        binding = models[side]
        model = binding['model']
        current = array(self.robot.get_joint_positions())[binding['dofs']]
        base = pose_matrix(*[array(value) for value in self.robot.get_position_orientation()])
        gripper = pose_matrix(*[array(value) for value in self.robot.links[model.tip].get_position_orientation()])
        eef = pose_matrix(*[array(value) for value in self.robot.get_relative_eef_pose(side)])
        # Crucially, bind_native_frames checks the original base->gripper FK
        # before deriving the fixed gripper->EEF transform; no root fit can hide
        # an incorrect model, joint ordering or units.
        model.bind_native_frames(current, np.linalg.inv(base) @ gripper, eef)
        return binding

    def _eef_rows(self, command, trace=None, *, record_joint_goal=False):
        if command.get('frame_id') != f'behavior-base-e{self.epoch}':
            raise ValueError('stale_state: end-effector target needs the current base frame_id')
        side = command['arm']
        if side not in {'left', 'right'}:
            raise ValueError('invalid_arm: choose left or right')
        use_trunk = command.get('use_trunk', False)
        if type(use_trunk) is not bool:
            raise ValueError('invalid_targets: use_trunk must be a boolean')
        if type(command.get('stop_on_stall', False)) is not bool:
            raise ValueError('invalid_targets: stop_on_stall must be a boolean')
        if type(command.get('stop_on_base_drift', False)) is not bool:
            raise ValueError('invalid_targets: stop_on_base_drift must be a boolean')
        validate_position_tolerance(command.get('position_tolerance_m', .005))
        finite_vector(command['position'], 3, 'position')
        quaternion = finite_vector(command['quaternion_wxyz'], 4, 'quaternion_wxyz')
        if abs(np.linalg.norm(quaternion) - 1) > 1e-4:
            raise ValueError('invalid_pose: quaternion must have unit norm')
        positive_steps(command.get('max_steps', 150), 150)
        binding = self._eef_model(side)
        model = binding['model']
        variables = np.arange(len(model.names)) if use_trunk else binding['arm_variables']
        lower, upper = self.lower, self.upper

        def measured_joints():
            return array(self.robot.get_joint_positions())[binding['dofs']]

        limit = command.get('max_trunk_delta_rad')
        if limit is not None:
            if not use_trunk or type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0:
                raise ValueError('invalid_targets: max_trunk_delta_rad requires trunk assistance and a positive finite value')
            trunk = np.flatnonzero(np.isin(binding['dofs'], self.dofs['trunk']))
            start = measured_joints()[trunk]
            model = copy(model)
            model.lower, model.upper = model.lower.copy(), model.upper.copy()
            actions = binding['actions'][trunk]
            model.lower[trunk] = np.maximum(np.maximum(model.lower[trunk], lower[actions]), start - limit)
            model.upper[trunk] = np.minimum(np.minimum(model.upper[trunk], upper[actions]), start + limit)
            if np.any(model.lower[trunk] >= model.upper[trunk]):
                raise ValueError('invalid_targets: trunk target limits have no joint interval')
            lower, upper = lower.copy(), upper.copy()
            lower[actions], upper[actions] = model.lower[trunk], model.upper[trunk]

        return planned_eef_rows(command, lambda: f'behavior-base-e{self.epoch}',
            lambda: self.robot.get_relative_eef_pose(side), measured_joints,
            self._hold(), binding['actions'], lower, upper, model, variables,
            trace if trace is not None else {}, get_odometry=lambda: self.odometry,
            record_joint_goal=record_joint_goal, odometry_step_limits=[2 * np.linalg.norm(self.base_scale[:2]) * self.dt,
                                  2 * abs(self.base_scale[2]) * self.dt])

    def step(self, command, expected_version, request_id):
        body = json.dumps({'command': command, 'expected_version': expected_version}, sort_keys=True, allow_nan=False)
        digest = hashlib.sha256(body.encode()).hexdigest()
        if request_id in self.requests:
            saved = self.requests[request_id]
            if saved['sha256'] != digest:
                raise ValueError('invalid_targets: request identity reused with different arguments')
            if saved.get('result') is None:
                raise RuntimeError('ambiguous_action: prior request has no completed receipt')
            return saved['result']
        if self.fault:
            raise RuntimeError('ambiguous_action: native execution is faulted; do not replay')
        if self.terminal or self.final_result is not None:
            raise ValueError('episode_terminated: no more actions')
        if type(expected_version) is not int or expected_version != self.version:
            raise ValueError('stale_state: expected version differs from native state')
        if not isinstance(request_id, str) or not request_id or len(request_id) > 160 or not all(c.isalnum() or c in '-_.' for c in request_id):
            raise ValueError('invalid_targets: invalid request ID')
        trace = {}
        rows = self._rows(command, trace)  # Validate every authored row before motion.
        before = self.read_state()
        self.requests[request_id] = {'sha256': digest}
        try:
            write_new(self.artifacts / 'requests' / (request_id + '.intent.json'), {'sha256': digest, 'command': command, 'before': before})
        except OSError as error:
            self.fault = {'request_id': request_id, 'type': type(error).__name__, 'message': str(error)}
            raise RuntimeError('infrastructure_failure: action intent could not be archived; no command was sent') from error
        import torch
        try:
            from collections import deque
            guard_base = (command['kind'] == 'base_move'
                          and callable(getattr(self.robot, 'get_position_orientation', None)))
            world_hist = deque(maxlen=15) if guard_base else None
            up_z_start = 1.0
            if guard_base:
                _, quat_init = [array(v) for v in self.robot.get_position_orientation()]
                up_z_start = float(Rotation.from_quat(quat_init).as_matrix()[2, 2])
            last_base_cmd = np.zeros(3)
            for step_idx, row in enumerate(rows):
                _, fields = self._fields()
                previous_velocity = fields['base_qvel'].astype(float)
                if guard_base:
                    last_base_cmd = np.asarray(row[self.layout['base']], dtype=float).copy()
                terminated, truncated, _ = self.evaluator._apply_actions(torch.as_tensor(row, dtype=torch.float32)[None, :], [0])
                self.actions += 1
                self.version += 1
                for side in self.grippers:
                    self.grippers[side] = float(row[self.layout['gripper_' + side]][0])
                _, fields = self._fields()
                velocity = (previous_velocity + fields['base_qvel']) / 2
                yaw = self.odometry[2] + velocity[2] * self.dt / 2
                self.odometry += np.r_[np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]) @ velocity[:2], velocity[2]] * self.dt
                if np.linalg.norm(velocity) > 1e-6 or np.any(np.asarray(row)[self.layout['base']] != 0):
                    self.epoch += 1
                self.terminal = bool(terminated[0]) or bool(truncated[0])
                if self.terminal:
                    break
                if guard_base:
                    pos_w, quat_w = [array(v) for v in self.robot.get_position_orientation()]
                    rot_w = Rotation.from_quat(quat_w).as_matrix()
                    up_z = float(rot_w[2, 2])
                    yaw_w = float(math.atan2(rot_w[1, 0], rot_w[0, 0]))
                    world_hist.append((pos_w[:2].copy(), yaw_w))
                    stalled_w = (step_idx >= 24 and len(world_hist) == 15
                                 and float(np.linalg.norm(pos_w[:2] - world_hist[0][0])) < 0.0025
                                 and abs(math.atan2(math.sin(yaw_w - world_hist[0][1]),
                                                    math.cos(yaw_w - world_hist[0][1]))) < 0.005)
                    tilted_w = (step_idx >= 15 and up_z < min(0.980, up_z_start - 0.008))
                    if tilted_w or stalled_w:
                        for _ in range(6):
                            if self.terminal:
                                break
                            pos_c, quat_c = [array(v) for v in self.robot.get_position_orientation()]
                            up_c = float(Rotation.from_quat(quat_c).as_matrix()[2, 2])
                            if up_c >= 0.9992:
                                break
                            settle_row = self._hold()
                            if up_c < 0.9985 and np.linalg.norm(last_base_cmd) > 1e-3:
                                settle_row[self.layout['base']] = np.clip(-0.25 * last_base_cmd, -0.35, 0.35)
                            _, f_prev = self._fields()
                            pv = f_prev['base_qvel'].astype(float)
                            term_s, trunc_s, _ = self.evaluator._apply_actions(
                                torch.as_tensor(settle_row, dtype=torch.float32)[None, :], [0])
                            self.actions += 1
                            self.version += 1
                            _, f_after = self._fields()
                            vel_s = (pv + f_after['base_qvel']) / 2
                            yaw_s = self.odometry[2] + vel_s[2] * self.dt / 2
                            self.odometry += np.r_[np.array([[math.cos(yaw_s), -math.sin(yaw_s)],
                                                             [math.sin(yaw_s), math.cos(yaw_s)]]) @ vel_s[:2], vel_s[2]] * self.dt
                            if np.linalg.norm(vel_s) > 1e-6 or np.any(settle_row[self.layout['base']] != 0):
                                self.epoch += 1
                            self.terminal = bool(term_s[0]) or bool(trunc_s[0])
                        trace['stop_reason'] = 'base_stalled'
                        break
            after = self.read_state()
            receipt = {'request_id': request_id, 'command': command, 'before': before, 'after': after,
                       'native_actions_delta': self.actions - before['counters']['native_actions'],
                       'physics_substeps_delta': after['physics_frame'] - before['physics_frame'],
                       'actual_duration_s': after['sim_time_s'] - before['sim_time_s']}
            feedback = motion_feedback(trace.get('resolved_joint_command', command), before, after, trace)
            if feedback is not None:
                receipt['motion'] = feedback
            result = {'receipt': receipt, 'state': after}
            write_new(self.artifacts / 'requests' / (request_id + '.receipt.json'), result)
            self.requests[request_id]['result'] = result
            return result
        except BaseException as error:
            self.fault = {'request_id': request_id, 'type': type(error).__name__, 'message': str(error)}
            write_new(self.artifacts / 'requests' / (request_id + '.ambiguous.json'), self.fault)
            raise RuntimeError('ambiguous_action: native command may have partially executed; do not replay') from error

    def finalize(self, reason='finish'):
        if self.final_result is not None:
            return self.final_result
        metrics = {}
        for metric in self.instance.metrics:
            metrics.update(metric.aggregate())
        aggregation = {}
        if self.actions == 0 and 'q_score' not in metrics:
            # MetricBase.aggregate returns {} before the first metric.step.
            # Use the initialized official TaskMetric's pure episode function;
            # do not advance physics, reset initial predicates or invent a score.
            try:
                from omnigibson.metrics.task_metric import TaskMetric
                candidates = [metric for metric in self.instance.metrics
                    if isinstance(metric, TaskMetric) and metric.env_accessor is self.instance.env_accessor]
                if (len(candidates) != 1 or candidates[0].timesteps != 0
                        or not hasattr(candidates[0], 'initial_predicate_states')
                        or candidates[0].state.get(self.instance.env_accessor.scene) != {}):
                    raise ValueError('One initialized bound official zero-step TaskMetric is required')
                zero_metrics = candidates[0]._compute_episode_metrics(self.instance.env_accessor, {})
                value = float(zero_metrics['q_score']['final'])
                if not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError('Official zero-step Q-score is not finite in0..1')
                metrics.update(zero_metrics)
                aggregation['aggregation_mode'] = 'zero_step_official_task_metric'
            except Exception as error:
                raise RuntimeError('infrastructure_failure: official zero-step task metric aggregation failed') from error
        native_success = bool(self.instance.env_accessor.success)
        q_score = float(metrics['q_score']['final'])
        outcome = json_metrics({'benchmark': 'behavior', 'native_evaluator': 'BEHAVIOR.BatchedEvaluator/TaskMetric',
            'episode_id': self.episode_id, 'task': self.spec['task']['name'], 'mode': self.mode,
            'instance_id': int(self.instance_id), 'success': native_success, 'score': q_score,
            'q_score': q_score, 'metrics': metrics, **aggregation, 'counters': self.read_state()['counters'],
            'reason': reason, 'valid': not bool(self.fault), 'execution_fault': self.fault})
        path = self.artifacts / 'private-outcome.json'
        write_new(path, outcome)
        self.final_result = {'private_outcome_ref': str(path)}
        return self.final_result

    def _release_app_cache(self):
        handle = getattr(self, '_app_cache_lock', None)
        self._app_cache_lock = None
        if handle is not None:
            try:
                fcntl.flock(handle, fcntl.LOCK_UN)
            finally:
                os.close(handle)

    def close(self):
        if self.closed:
            return {}
        self.closed = True
        app_stopped = not getattr(self, '_app_cache_app_started', False)
        try:
            if self.evaluator is not None:
                try:
                    self.evaluator.env.close()
                finally:
                    self.og.shutdown()
                    app_stopped = True
            elif hasattr(self, 'og'):
                self.og.shutdown()
                app_stopped = True
        finally:
            # Failed shutdown keeps the lease until process exit: a second app
            # must never access a cache that may still be in use.
            if app_stopped:
                self._release_app_cache()
        return {}
