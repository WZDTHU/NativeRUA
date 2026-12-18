# Incorporated from NativeRUA e0190ddb, Apache-2.0; source: nativerua/benches/libero/session.py.
# Algorithm lineage and integration changes: docs/source-manifest.json.
"""A LIBERO-PRO episode: the simulator server, the robot calls, the task card and the verdict.

The server (:mod:`.server`) runs in the LIBERO-PRO Python environment; :class:`LiberoSession` starts
it, opens the episode (task ``<suite>_t<i>``, seed -> initial state) and answers the cells' robot
calls through :class:`LiberoHost`.  Records: ``server.log`` (the server's output) next to the
usual files; ``states.jsonl`` has one line per control step.

NativeLiberoSession uses the installed official environment and owns its native
connection, version, public state and evidence directly. It shares the mature
task card, host/controller and RGB-D algorithms with LiberoSession.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any
import uuid

import numpy as np

from nativerua.adapters._common import arm as A
from nativerua.adapters._common.pose import shown_angles
from nativerua.adapters._common.process import NativeSession
from nativerua.adapters._common.session import ArmSession, SimError, SimRefused
from nativerua.adapters.libero import protocol as P
from nativerua.adapters._common.armhost import ARM_CALLS, ArmHost, camera_checker
from nativerua.core.errors import HarnessError
from nativerua.resources import RESOURCE_ROOT


# Incorporated from NativeRUA e0190ddb, Apache-2.0; source: nativerua/benches/libero/host.py.
# Algorithm lineage and integration changes: docs/source-manifest.json.
PUBLIC = ARM_CALLS
CAMS = tuple(P.CAMERAS)
ALIASES = {"agent": "agentview", "agent_view": "agentview", "front": "agentview", "eye_in_hand": "wrist",
           "robot0_eye_in_hand": "wrist", "hand": "wrist"}
check_cam = camera_checker(CAMS, ALIASES)
#: the gap between the finger pads when fully open (m)
FINGER_STROKE_M = 0.08


class LiberoHost(ArmHost):
    public = PUBLIC
    cams = CAMS
    aliases = ALIASES
    table_z = 0.005
    table_xy = ((0.05, 0.90), (-0.50, 0.50))
    finger_stroke_m = FINGER_STROKE_M
    step_s = P.STEP_S
    unreachable_note = ("the arm cannot get there (its base does not move): ask for another pitch or height, or a "
                        "point nearer the arm")
    stalled_advice = "ask for another pitch, or come from nearer the arm"
    stretched_advice = "aim at a point nearer the arm, or at another pitch"
    jammed_advice = "to get there, come from another side or pitch, or aim nearer the arm"

    def _table_z_for(self, obs: dict, cam_objs: dict) -> float:
        av = cam_objs.get("agentview")
        if av is not None:
            cx = float(av.position[0])
            if abs(cx - 1.1166) < 0.05:
                return 0.0057
            if abs(cx - 1.3186) < 0.05:
                return -0.0110
            if abs(cx - 1.2086) < 0.05:
                return -0.0307
            if abs(cx - 1.4966) < 0.05:
                return 0.0012
        return float(self.table_z)


ROOT = RESOURCE_ROOT
CAMERA_WORDS = {"agentview": "across the workspace, facing the robot and looking down at the table in front of it",
                "wrist": "on the hand, looking where the fingers point"}


class LiberoSession(ArmSession):
    bench = "libero"
    proxy = "nativerua.adapters.libero.proxy"
    server_module = "nativerua.adapters.libero.server"
    host_class = LiberoHost

    def __init__(self, info: dict[str, Any], *, python: str, env_file: str | None = None,
                 egl_device: str | None = None, size: int = P.IMAGE_SIZE):
        super().__init__(info, python=python, env_file=env_file, egl_device=egl_device, size=size)
        self.task = str(info["task_name"])
        self.seed = int(info["eval_seed"])
        self.suite, self.index = P.parse_task(self.task)

    def open_args(self) -> dict[str, Any]:
        return {"task": self.task, "seed": self.seed}

    # -- names -----------------------------------------------------------------------------------
    def record_name(self) -> str | None:
        return f"{self.task}_s{self.seed}"

    def labels(self) -> dict[str, Any]:
        return {"task": self.task, "seed": self.seed, "suite": self.suite}

    def card(self, settings) -> tuple[str, dict]:
        f, host = self.facts, self.host
        horizon = int(f.get("horizon") or P.official_steps(self.task))
        tcp = host.start_tcp
        p, y, r = (round(v) + 0 for v in shown_angles(tcp[:3, :3]))  # + 0: no "-0"
        xyz = ", ".join(f"{v:.3f}" for v in tcp[:3, 3])
        opening = max(0.0, min(1.0, float(host.proprio["width"]) / FINGER_STROKE_M))
        lines = ["# Task card", "",
                 f"Instruction (from the benchmark; it is authoritative): {f.get('instruction')!r}",
                 f"Task: {self.task} (LIBERO-PRO, task {self.index} of {self.suite})",
                 f"Step budget: {horizon} steps ({horizon * P.STEP_S:.0f} s of simulated time) for the whole episode "
                 f"(used so far: {self.step or 0}). The episode ends by itself the moment the task is done.",
                 f"Start pose of the hand (robot.home() returns to it): grasp point ({xyz}), pitch {p} yaw {y} "
                 f"roll {r}, gripper opening {opening:.2f}.",
                 "The arm frame has its origin at the arm's base plate, x forward (toward the workspace), y to the "
                 "left, z up; the robot does not move."]
        shown = [c for c in self.cams if c in self.first]
        words = "; ".join(f"{c} ({CAMERA_WORDS[c]})" for c in shown)
        lines.append(f"Pictures 1-{len(shown)} below: {words}, at the start (native resolution); they stay in the conversation.")
        lines.append("Remember: as long as you are still receiving observations, the task is NOT complete yet (还在收到观测，任务就没完成)!")
        used = {"task": self.task, "skill": False}
        return "\n".join(lines) + "\n", used

    def result_fields(self, verdict: dict) -> dict[str, Any]:
        f = self.facts
        return {"task": self.task, "seed": self.seed, "suite": self.suite, "task_index": self.index,
                "init_state": f.get("init_state"), "robot": f.get("robot"), "instruction": self.instruction}


def _json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(item) for item in value]
    return value


def _memory_state(state, binding):
    """Publish the same base frame and grip-site tool pose as Hexa robot.state()."""
    result = copy.deepcopy(state)
    arm_from_episode = np.asarray(binding['T_arm_native_episode'], float)
    canonical_from_tool = np.linalg.inv(np.asarray(binding['T_tool_canonical'], float))
    for arm in result.get('arms', {}).values():
        native = np.eye(4)
        native[:3, :3] = A.quat_matrix(arm['pose']['quaternion_wxyz'])
        native[:3, 3] = arm['pose']['position_m']
        tool = arm_from_episode @ native @ canonical_from_tool
        rv = A.rotvec(tool[:3, :3])
        angle = float(np.linalg.norm(rv))
        q = np.r_[np.cos(angle / 2), rv * (np.sin(angle / 2) / angle)] if angle > 1e-12 else np.array([1., 0., 0., 0.])
        arm['pose'] = {'position_m': tool[:3, 3].tolist(), 'quaternion_wxyz': q.tolist()}
        arm['tcp_frame'] = 'native_grip_site_nativerua_tool'
    result['coordinate_frame'] = binding['frame_id']
    result['pose_axes'] = {'approach': '+X', 'closing': '+Y', 'cross': '+Z'}
    return result


class NativeLiberoSession(LiberoSession):
    def public_sdk_descriptor(self):
        """The opened implicit-arm SDK uses its calibrated fixed baseplate frame."""
        if self.host is None or self.binding is None or self.state is None:
            raise ValueError('Open the public robot SDK before requesting its contract')
        frame = self.binding['frame_id']
        if self.state.get('coordinate_frame') != frame or len(self.state.get('arms', {})) != 1:
            raise ValueError('The public arm/frame binding is incomplete')
        arm, = self.state['arms']
        move = {'frame_id': frame, 'tcp_frame': 'native_grip_site_nativerua_tool',
                'pose_reference': 'grasp_point', 'position_unit': 'm', 'angle_unit': 'degree',
                'orientation_convention': 'Rz(yaw) Ry(pitch) Rx(roll); +X approach, +Y closing',
                'target_types': ['Thing', 'Spot', 'SingleArmMove', 'SingleArmStatus']}
        geometry = {'frame_id': frame, 'position_unit': 'm', 'frame_argument': 'implicit'}
        perception = {name: {} for name in ('image', 'look', 'camera')}
        if self.depth:
            perception['depth'] = {}
        perception.update(to_world=dict(geometry), to_pixel=dict(geometry))
        if self.perception and self.host.scene is not None:
            perception.update(find={}, measure={})
        return {'episode_id': self.state['episode_id'], 'frame_id': frame,
                'arms': {arm: {'arm_argument': 'implicit', 'move_to': move,
                               'gripper': {'opening_unit': 'fraction_0_closed_1_open'}}},
                'perception': perception}

    def __init__(self, spec):
        self.spec = copy.deepcopy(spec)
        backend, task, init = spec['backend'], spec['task'], spec.get('init', {})
        width, height = int(backend.get('width', 256)), int(backend.get('height', 256))
        if width != height:
            raise ValueError('The upstream LIBERO camera profile requires square images')
        has_depth = backend.get('depth', (spec.get('harness') or {}).get('depth', False))
        info = {'task_name': f"{task['suite']}_t{int(task['task_id'])}", 'eval_seed': int(init.get('seed', 0)),
                'depth': bool(has_depth)}
        super().__init__(info, python=backend['python'], size=width)
        self.native = None
        self.reset = None
        self.artifacts = None
        self.version = None
        self.state = None
        self.snapshot = None
        self.binding = None
        self.snapshots = {}
        self.events = []
        self.private_outcome_path = None
        self._private_outcome = None

    def start_server(self, log_path):
        if getattr(self, 'depth', False) and 'depth' not in (self.spec.get('backend') or {}):
            self.spec.setdefault('backend', {})['depth'] = True
        self.artifacts = Path(log_path).parent / 'native'
        self.native = NativeSession(self.spec, self.artifacts)
        try:
            self.reset = self.native.call('reset')
        except BaseException:
            native, self.native = self.native, None
            native.close(force=True)
            raise
        self.version = self.reset['state']['state_version']
        self.state = self.reset['state']

    def call(self, operation, **arguments):
        try:
            reply = self.native.call('hexa_call', operation=operation, arguments=_json(arguments),
                                     request_id='hexa-' + uuid.uuid4().hex, expected_version=self.version)
        except HarnessError as error:
            raise SimError(f'{error.code}: {error}') from error
        self.version = reply['native_state_version']
        try:
            if 'facts' in reply:
                self.binding = reply['facts']['binding']
            if self.binding is None:
                raise ValueError('Native LIBERO frame binding must be opened before publishing memory')
            self.state = _memory_state(reply['public_state'], self.binding)
            self.snapshot = self._memory_snapshot(reply.get('public_snapshot'))
            for kind, payload in reply.get('public_events', []):
                if kind == 'observation':
                    payload = self._memory_snapshot(payload)
                elif kind == 'state':
                    payload = _memory_state(payload, self.binding)
                elif kind == 'action':
                    payload = copy.deepcopy(payload)
                    for key in ('before', 'after'):
                        payload['receipt'][key] = _memory_state(payload['receipt'][key], self.binding)
                    payload['receipt']['coordinate_frame'] = self.binding['frame_id']
                self.events.append((kind, payload))
            if operation == 'open':
                self.events.append(('state', copy.deepcopy(self.state)))
        except Exception as error:
            self.native.fault = {'operation': 'public_memory_projection', 'error': str(error)}
            raise SimError('Native evidence could not be published consistently: ' + str(error)) from error
        if not reply.get('ok'):
            if reply.get('status') and operation != 'open':
                self.status = dict(reply['status'])
            raise SimRefused(reply.get('error', 'Native operation refused'), reply.get('status'))
        if 'obs' in reply:
            for key, dtype in (('images', np.uint8), ('depth', np.float32), ('robot', bool)):
                reply['obs'][key] = {camera: np.asarray(value, dtype=dtype) for camera, value in reply['obs'][key].items()}
        if reply.get('status'):
            self.status = dict(reply['status'])
        return reply

    def _memory_snapshot(self, snapshot):
        if snapshot is None:
            return None
        source_id = snapshot['snapshot_id']
        if source_id in self.snapshots:
            source, derived = self.snapshots[source_id]
            if source != snapshot:
                raise ValueError('Native snapshot identity changed its source evidence')
            return copy.deepcopy(derived)
        if Path(source_id).name != source_id:
            raise ValueError('Native snapshot ID must be a filename component')
        derived = copy.deepcopy(snapshot)
        derived['snapshot_id'] = source_id + '-hexa-base'
        derived['source_snapshot_id'] = source_id
        derived['coordinate_frame'] = derived['episode_frame_id'] = self.binding['frame_id']
        transform = np.asarray(self.binding['T_arm_native_episode'], float)
        frames = {}
        for camera, frame in derived['frames'].items():
            frame['native_camera_id'] = camera
            alias = 'wrist' if camera == 'robot0_eye_in_hand' else camera
            frame['T_episode_camera'] = (transform @ np.asarray(frame['T_episode_camera'], float)).tolist()
            frame['episode_frame_id'] = self.binding['frame_id']
            frame['camera_axes'] = 'optical_x_right_y_down_z_forward'
            if 'calibration_sha256' in frame:
                frame['source_calibration_sha256'] = frame.pop('calibration_sha256')
            calibration = {key: frame[key] for key in ('K', 'T_episode_camera')}
            frame['calibration_sha256'] = hashlib.sha256(json.dumps(calibration, sort_keys=True, allow_nan=False).encode()).hexdigest()
            if 'camera_id' in frame:
                frame['camera_id'] = alias
            frames[alias] = frame
        derived['frames'] = frames
        # Keep the original RPC snapshot and the derived calibration together.
        # RGB/depth paths and their hashes are unchanged, and memory rechecks them.
        path = self.artifacts / 'hexa-memory-observations' / (derived['snapshot_id'] + '.json')
        derived['derivation_ref'] = str(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as handle:
            json.dump({'source_native_snapshot': snapshot, 'public_snapshot': derived,
                       'binding': self.binding}, handle, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        self.snapshots[source_id] = (copy.deepcopy(snapshot), copy.deepcopy(derived))
        return derived

    def image_shapes(self):
        return {camera: list(image.shape) for camera, image in self.first.items()}

    def adapt_system_prompt(self, text):
        shapes = list(self.image_shapes().values())
        if not shapes or any(shape != shapes[0] for shape in shapes):
            raise ValueError('LIBERO prompt needs the actual, equal-sized initial camera images')
        height, width, channels = shapes[0]
        if channels != 3:
            raise ValueError('LIBERO prompt expects decoded RGB camera images')
        return (text.replace('Pictures are 512 x 512.', f'Pictures are {width} x {height}.')
                    .replace('(512, 512, 3)', f'({height}, {width}, 3)')
                    .replace('(512, 512)', f'({height}, {width})'))

    def card(self, settings):
        text, used = super().card(settings)
        used['generic_skills'] = []
        shapes = self.image_shapes()
        used['image_shapes'] = shapes
        used['memory_coordinate_frame'] = self.binding['frame_id']
        used['segmentation_available'] = self.perception
        used['depth'] = bool(getattr(self, 'depth', False))
        text += '\nActual raw camera grids in this episode (no resize):\n'
        has_d = bool(getattr(self, 'depth', False))
        for camera, (height, width, channels) in shapes.items():
            d_info = f'depth shape ({height}, {width}); ' if has_d else 'optical depth disabled (pure-RGB 3D perception active); '
            text += (f'- {camera}: RGB shape ({height}, {width}, {channels}); {d_info}'
                     f'pixel (x,y) has 0 <= x < {width}, 0 <= y < {height}.\n')
        import os as _os
        if _os.environ.get("NATIVERUA_PURE_RGB_NO_SEG_CARD") == "1" and not has_d:
            text += ('Optical depth is disabled (depth=False). For a feature visible in two views use '
                     'robot.to_world(cam, xy, pair=(cam2, xy2)). For a known plane height pass z=.\n')
            text += ('Memory arm0 poses and camera transforms use the same fixed robot-base frame as robot.goto/state, '
                     'with Hexa tool +X approach, +Y closing, +Z cross. The TCP is the measured native grip site; '
                     'its calibrated pad-centre offset is recorded in the frame binding. Historical observation IDs '
                     'ending in -hexa-base keep their original RGB/depth pixels and identify this derived frame.\n')
            text += ('Segmentation is unavailable in this episode: robot.find and robot.measure cannot be used. '
                     'RGB and calibrated cameras remain available. For a visible pixel use robot.to_world(camera, (x,y)) '
                     'for a surface estimate; a surface point does not establish object identity, a grasp pose or a successful grasp.\n')
        else:
            if not has_d:
                text += ('Note: Optical depth is disabled (depth=False). Do NOT call robot.depth(cam). '
                         'robot.measure(...) and robot.to_world(cam, xy) automatically compute 3D coordinates '
                         'from multi-view RGB silhouettes (visual hull) and stereo matching; for a visible feature '
                         'seen in two views pass pair=(cam2, (u2, v2)), or pass an observed plane height z= to robot.to_world(cam, (u, v), z=...).\n')
            text += ('Memory arm0 poses and camera transforms use the same fixed robot-base frame as robot.goto/state, '
                     'with Hexa tool +X approach, +Y closing, +Z cross. The TCP is the measured native grip site; '
                     'its calibrated pad-centre offset is recorded in the frame binding. Historical observation IDs '
                     'ending in -hexa-base keep their original RGB/depth pixels and identify this derived frame.\n')
        return text, used

    def public_snapshot(self):
        return copy.deepcopy(self.snapshot) if self.native else None

    def public_state(self):
        return copy.deepcopy(self.state) if self.native else None

    def drain_public_events(self):
        if self.native is None:
            return []
        events, self.events = self.events, []
        return events

    @property
    def verdict(self):
        return copy.deepcopy(self._private_outcome)

    @property
    def infrastructure_failure(self):
        return self.failure or getattr(self.native, 'fault', None)

    def conclude(self, timeout_s):
        self.finished = True
        if self._private_outcome is None:
            if self.failure or self.native is None or self.native.fault:
                outcome = {'success': None, 'score': None, 'ungraded': True, 'reason': self.failure or 'native_channel_fault'}
            else:
                outcome = self.native.call('finalize', reason='hexa_episode_conclude')
            self._private_outcome = {**outcome, 'step': self.step, 'step_limit': self.step_limit,
                                     'init_identity': self.reset['init_identity'] if self.native else None}
            self.private_outcome_path = str(Path(self.rec.dir) / 'private-outcome.json')
            Path(self.private_outcome_path).write_text(json.dumps(self._private_outcome, indent=2, allow_nan=False) + '\n')
        return self.verdict

    def close(self):
        try:
            # ArmSession closes the SAM scene; its unused legacy server stays None.
            super().close()
        finally:
            if self.native is not None:
                self.native.close()
                self.native = None


def create_session(spec, artifacts):
    return NativeLiberoSession(spec)

