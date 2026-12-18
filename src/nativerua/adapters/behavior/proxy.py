"""Public BEHAVIOR SDK: measured robot-base coordinates and native joint positions.

Base turns use degrees. Quaternions are wxyz. This SDK does not expose a fixed
simulator-world frame, private evaluation, object truth, or a task-success test.
"""


class _SliceableDict(dict):
    """Dict that also supports string-like slicing (d[:1500]) and .text/.content access."""

    def __getitem__(self, key):
        if isinstance(key, slice):
            text = self.get('text') if isinstance(self.get('text'), str) else repr(dict(self))
            return text[key]
        return super().__getitem__(key)

    def __deepcopy__(self, memo):
        import copy
        return _SliceableDict({k: copy.deepcopy(v, memo) for k, v in self.items()})

    @property
    def text(self):
        return self.get('text', '')

    @property
    def content(self):
        return self.get('text', '')


class _TrunkList(list):
    """Trunk joint position list that also supports dict-like ['joint_positions'] / ['positions'] access."""

    def __getitem__(self, key):
        if isinstance(key, str):
            if key in ('joint_positions', 'positions', 'qpos', 'joints'):
                return list(self)
            raise KeyError(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key in ('joint_positions', 'positions', 'qpos', 'joints'):
            return list(self)
        return default

    def keys(self):
        return ['joint_positions', 'positions']

    def __contains__(self, key):
        if isinstance(key, str):
            return key in ('joint_positions', 'positions', 'qpos', 'joints')
        return super().__contains__(key)

    def __reduce__(self):
        return (list, (list(self),))


class _MatrixList(list):
    """Nested list (e.g. camera K or T_episode_camera) that also supports numpy tuple slicing T[:3, :3]."""

    def __getitem__(self, key):
        if isinstance(key, tuple):
            import numpy as np
            return np.asarray(self, dtype=float)[key]
        return super().__getitem__(key)

    @property
    def shape(self):
        import numpy as np
        return np.asarray(self, dtype=float).shape

    @property
    def T(self):
        import numpy as np
        return np.asarray(self, dtype=float).T

    def __reduce__(self):
        return (list, (list(self),))


class _OdometryDict(dict):
    """Odometry dict that also supports x/y/yaw/pose aliases and np.round / np.asarray."""

    def __missing__(self, key):
        if key == 'pose':
            return self
        if key in ('x', 'x_m'):
            if dict.__contains__(self, 'x_m'):
                return dict.__getitem__(self, 'x_m')
            if dict.__contains__(self, 'x'):
                return dict.__getitem__(self, 'x')
            pos = dict.get(self, 'position_m')
            if isinstance(pos, (list, tuple)) and len(pos) >= 1:
                return pos[0]
        if key in ('y', 'y_m'):
            if dict.__contains__(self, 'y_m'):
                return dict.__getitem__(self, 'y_m')
            if dict.__contains__(self, 'y'):
                return dict.__getitem__(self, 'y')
            pos = dict.get(self, 'position_m')
            if isinstance(pos, (list, tuple)) and len(pos) >= 2:
                return pos[1]
        if key == 'yaw':
            if dict.__contains__(self, 'yaw_rad'):
                return dict.__getitem__(self, 'yaw_rad')
            if dict.__contains__(self, 'yaw_deg'):
                import math
                return math.radians(float(dict.__getitem__(self, 'yaw_deg')))
        raise KeyError(key)

    def get(self, key, default=None):
        if dict.__contains__(self, key):
            return dict.__getitem__(self, key)
        try:
            return self.__missing__(key)
        except KeyError:
            return default

    def __contains__(self, key):
        if dict.__contains__(self, key):
            return True
        try:
            self.__missing__(key)
            return True
        except KeyError:
            return False

    def __array__(self, dtype=None):
        import numpy as np
        pos = dict.get(self, 'position_m')
        default_x = pos[0] if isinstance(pos, (list, tuple)) and len(pos) >= 1 else 0.0
        default_y = pos[1] if isinstance(pos, (list, tuple)) and len(pos) >= 2 else 0.0
        x = float(dict.get(self, 'x_m', dict.get(self, 'x', default_x)))
        y = float(dict.get(self, 'y_m', dict.get(self, 'y', default_y)))
        yaw = dict.get(self, 'yaw_rad', dict.get(self, 'yaw'))
        if yaw is None and dict.__contains__(self, 'yaw_deg'):
            import math
            yaw = math.radians(float(dict.__getitem__(self, 'yaw_deg')))
        return np.asarray([x, y, float(yaw or 0.0)], dtype=dtype or float)

    def __round__(self, n=3):
        return _OdometryDict({
            k: (round(float(v), n) if isinstance(v, (int, float)) else v)
            for k, v in self.items()
        })

    def __reduce__(self):
        return (dict, (dict(self),))


class _ArmStateDict(dict):
    """Arm state dict supporting direct pose/position aliases via __missing__."""

    def __missing__(self, key):
        raw_pose = dict.get(self, 'pose')
        pose = raw_pose if isinstance(raw_pose, dict) else {}
        if key in ('eef_position_m', 'position_m', 'position', 'eef_pos', 'pos'):
            if 'position_m' in pose:
                return pose['position_m']
        if key in ('eef_quaternion_wxyz', 'quaternion_wxyz', 'quaternion', 'quat'):
            if 'quaternion_wxyz' in pose:
                return pose['quaternion_wxyz']
        if key == 'eef_pose':
            return pose
        if key in ('joints', 'positions'):
            if dict.__contains__(self, 'joint_positions'):
                return dict.__getitem__(self, 'joint_positions')
        raise KeyError(key)

    def get(self, key, default=None):
        if dict.__contains__(self, key):
            return dict.__getitem__(self, key)
        try:
            return self.__missing__(key)
        except KeyError:
            return default

    def __contains__(self, key):
        if dict.__contains__(self, key):
            return True
        try:
            self.__missing__(key)
            return True
        except KeyError:
            return False

    def __reduce__(self):
        return (dict, (dict(self),))


def _compute_held_arms(arms):
    if not isinstance(arms, dict):
        return []
    return [
        s for s in ('left', 'right')
        if isinstance(arms.get(s), dict)
        and ((arms[s].get('gripper') or {}).get('command', 1.0) < 0)
        and max((arms[s].get('gripper') or {}).get('positions') or [0.0]) > 0.004
    ]


class _StateDict(dict):
    """Public state dict supporting 'frame', 'trunk', 'left'/'right' aliases via __missing__."""

    def __init__(self, data=()):
        super().__init__(data)
        arms = dict.get(self, 'arms')
        if isinstance(arms, dict):
            self['arms'] = {
                k: (_ArmStateDict(v) if isinstance(v, dict) else v)
                for k, v in arms.items()
            }
            self['held_arms'] = _compute_held_arms(self['arms'])
        odom = dict.get(self, 'odometry')
        if isinstance(odom, dict) and not isinstance(odom, _OdometryDict):
            self['odometry'] = _OdometryDict(odom)
        tp = dict.get(self, 'trunk_positions')
        if isinstance(tp, list) and not isinstance(tp, _TrunkList):
            self['trunk_positions'] = _TrunkList(tp)

    def __missing__(self, key):
        if key in ('frame', 'frame_id') and dict.__contains__(self, 'coordinate_frame'):
            return dict.__getitem__(self, 'coordinate_frame')
        if key == 'trunk' and dict.__contains__(self, 'trunk_positions'):
            tp = dict.__getitem__(self, 'trunk_positions')
            return _TrunkList(tp) if isinstance(tp, list) and not isinstance(tp, _TrunkList) else tp
        if key == 'head' and dict.__contains__(self, 'trunk_positions'):
            return {'positions': dict.__getitem__(self, 'trunk_positions')}
        if key in ('left', 'right'):
            arms = dict.get(self, 'arms')
            if isinstance(arms, dict) and key in arms:
                return arms[key]
        if key in ('left_eef', 'right_eef'):
            side = key.split('_')[0]
            arms = dict.get(self, 'arms')
            if isinstance(arms, dict) and side in arms and isinstance(arms[side], dict):
                return arms[side].get('pose', {})
        if key == 'base' and (dict.__contains__(self, 'odometry') or dict.__contains__(self, 'base_pose')):
            raw_odom = dict.get(self, 'odometry') or dict.get(self, 'base_pose')
            odom = _OdometryDict(raw_odom) if isinstance(raw_odom, dict) else {}
            return _OdometryDict({**odom, 'odometry': odom, 'velocity': dict.get(self, 'base_velocity')})
        if key == 'held_arms' and dict.__contains__(self, 'arms'):
            return _compute_held_arms(dict.get(self, 'arms'))
        raise KeyError(key)

    def get(self, key, default=None):
        if dict.__contains__(self, key):
            return dict.__getitem__(self, key)
        try:
            return self.__missing__(key)
        except KeyError:
            return default

    def __contains__(self, key):
        if dict.__contains__(self, key):
            return True
        try:
            self.__missing__(key)
            return True
        except KeyError:
            return False

    def __reduce__(self):
        return (dict, (dict(self),))


class _CameraList(list):
    """List of camera names that also supports dict-like lookup (obs['cameras']['head']) and .keys()."""

    def __init__(self, seq=(), robot_ref=None):
        super().__init__(seq)
        self._robot_ref = robot_ref

    def keys(self):
        return [c['name'] if isinstance(c, dict) and 'name' in c else str(c) for c in self]

    def values(self):
        return [self[k] for k in self.keys()]

    def items(self):
        return [(k, self[k]) for k in self.keys()]

    def get(self, key, default=None):
        try:
            return self[key]
        except Exception:
            return default

    def __getitem__(self, key):
        if isinstance(key, str):
            for item in self:
                if isinstance(item, dict) and item.get('name') == key:
                    return item
            if self._robot_ref is not None:
                info = {'name': key}
                try:
                    info.update(self._robot_ref.camera(key))
                    img = self._robot_ref.image(key)
                    info['rgb'] = img
                    info['image'] = img
                    info['depth'] = self._robot_ref.depth(key)
                except Exception:
                    pass
                return info
            return {'name': key}
        return super().__getitem__(key)


class _LookResult(_StateDict):
    """Observation dict from robot.look() that falls back to robot.state() on missing keys."""

    def __init__(self, data=(), state_fn=None):
        super().__init__(data)
        self._state_fn = state_fn
        self._cached_state = None
        robot_ref = getattr(state_fn, '__self__', None)
        cams = dict.get(self, 'cameras')
        if isinstance(cams, list) and not isinstance(cams, _CameraList):
            self['cameras'] = _CameraList(cams, robot_ref=robot_ref)

    def _state(self):
        if self._cached_state is None and callable(self._state_fn):
            try:
                st = self._state_fn()
                self._cached_state = _StateDict(st) if isinstance(st, dict) else {}
            except Exception:
                self._cached_state = {}
        return self._cached_state if isinstance(self._cached_state, dict) else {}

    def __missing__(self, key):
        if key in ('images', 'rgb', 'depths', 'depth'):
            robot_ref = getattr(self._state_fn, '__self__', None)
            if robot_ref is not None:
                mode = 'depth' if key in ('depths', 'depth') else 'image'
                cams = dict.get(self, 'cameras') or ('head', 'left_wrist', 'right_wrist')
                cam_names = [c['name'] if isinstance(c, dict) and 'name' in c else str(c) for c in cams]
                out = {}
                for cn in cam_names:
                    try:
                        out[cn] = getattr(robot_ref, mode)(cn)
                    except Exception:
                        pass
                return out
        try:
            return super().__missing__(key)
        except KeyError:
            st = self._state()
            return st[key]

    def __reduce__(self):
        return (dict, (dict(self),))


class _TaskDict(dict):
    """Task dictionary that also supports attribute access and () invocation."""

    def __call__(self):
        return self

    @property
    def steps_left(self):
        step, limit = self.get('step'), self.get('step_limit')
        return None if step is None or limit is None else max(0, int(limit) - int(step))

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


class _BoundTask:
    """Lazy descriptor wrapper so both `robot.task` and `robot.task()` work with 1 RPC."""

    def __init__(self, robot):
        self._robot = robot

    def _fetch(self):
        raw = self._robot._call('task', (), {})
        return _TaskDict(raw) if isinstance(raw, dict) else raw

    def __call__(self):
        return self._fetch()

    def __getitem__(self, key):
        return self._fetch()[key]

    def get(self, key, default=None):
        return self._fetch().get(key, default)

    def keys(self):
        return self._fetch().keys()

    def items(self):
        return self._fetch().items()

    def values(self):
        return self._fetch().values()

    def __iter__(self):
        return iter(self._fetch())

    def __len__(self):
        return len(self._fetch())

    def __contains__(self, key):
        return key in self._fetch()

    def __getattr__(self, name):
        return getattr(self._fetch(), name)

    def __eq__(self, other):
        return self._fetch() == other

    def __repr__(self):
        return repr(self._fetch())

    def __str__(self):
        return str(self._fetch())


class _TaskProperty:
    """Public instruction and remaining native steps; works as both robot.task and robot.task()."""

    def __get__(self, instance, owner=None):
        if instance is None:
            return self
        return _BoundTask(instance)


_HELPER_SOURCE = """
import numpy as np
import math
try:
    import cv2
except Exception:
    cv2 = None

INIT_TRUNK = [1.0228, -1.4453, -0.4699, 0.0]
TALL_TRUNK = [0.45, -0.40, 0.0, 0.0]
_CAM_CACHE = {}
obs = {}
api = None
frame = 'behavior-base-e0'
snap = None

def refresh(cams='all', grid=True, tile=False, **kw):
    global obs, api, frame, snap, INIT_TRUNK
    if np.get_printoptions().get('precision', 8) < 3:
        np.set_printoptions(precision=4, suppress=True)
    look_obs = robot.look(cams, grid=grid, tile=False, **kw)
    st = robot.state()
    if st.get('state_version') == 0 and st.get('trunk_positions'):
        INIT_TRUNK = list(st['trunk_positions'])
    obs = _LookResult({**st, **look_obs}, robot.state)
    api = robot.capabilities()
    frame = obs['coordinate_frame']
    snap = obs['snapshot_id']
    return obs

def _cam_calib(cam):
    global obs, api, frame, snap
    if not snap or not frame:
        refresh('all')
    key = (cam, snap, frame)
    if key not in _CAM_CACHE:
        try:
            c = robot.camera(cam)
        except ValueError:
            refresh(cam, grid=True)
            key = (cam, snap, frame)
            c = robot.camera(cam)
        try:
            d = np.asarray(robot.depth(cam), dtype=float)
        except Exception:
            d = None
        K_inv = np.linalg.inv(np.asarray(c['K'], dtype=float))
        T = np.asarray(c['T_episode_camera'], dtype=float)
        if len(_CAM_CACHE) > 6:
            _CAM_CACHE.clear()
        _CAM_CACHE[key] = (d, K_inv, T[:3, :3], T[:3, 3])
    return _CAM_CACHE[key]

def pixel(cam, uv, radius=1, z=None, pair=None):
    w, h = (720, 720) if cam == 'head' else (480, 480)
    u = int(np.clip(round(float(uv[0])), 0, w - 1))
    v = int(np.clip(round(float(uv[1])), 0, h - 1))
    r = int(np.clip(int(radius), 0, 5))
    if not snap or not frame:
        refresh('all')
    if z is not None or pair is not None:
        return robot._call('to_base', (cam, (u, v)), {'radius': r, 'z': z, 'pair': pair})
    d, K_inv, R_cam, t_cam = _cam_calib(cam)
    if d is None:
        return robot._call('to_base', (cam, (u, v)), {'radius': r, 'z': z, 'pair': pair})
    win = d[max(0, v - r):v + r + 1, max(0, u - r):u + r + 1]
    val = win[np.isfinite(win) & (win > 0)]
    if not val.size:
        return {'valid': False, 'frame_id': frame, 'pixel': [float(u), float(v)], 'reason': 'no_valid_depth'}
    z_d = float(np.median(val))
    pt = R_cam @ (K_inv @ np.array([float(u), float(v), 1.0]) * z_d) + t_cam
    return {'valid': True, 'frame_id': frame, 'pixel': [float(u), float(v)],
            'position_m': pt.tolist(), 'depth_m': z_d, 'depth_spread_m': float(val.max() - val.min())}

def mask_cloud(cam, mask, z=0.0):
    d, K_inv, R_cam, t_cam = _cam_calib(cam)
    if d is None:
        ys, xs = np.nonzero(np.asarray(mask, dtype=bool))
        if not len(xs):
            return np.zeros((0, 3), dtype=float)
        dirs = (K_inv @ np.vstack([xs, ys, np.ones(len(xs))])).T @ R_cam.T
        norms = np.linalg.norm(dirs, axis=1, keepdims=True)
        dirs = dirs / np.maximum(norms, 1e-9)
        ok = np.abs(dirs[:, 2]) > 1e-5
        if not np.any(ok):
            return np.zeros((0, 3), dtype=float)
        t_p = (float(z) - t_cam[2]) / dirs[ok, 2]
        keep = t_p > 0
        if not np.any(keep):
            return np.zeros((0, 3), dtype=float)
        return t_cam + dirs[ok][keep] * t_p[keep, None]
    ys, xs = np.nonzero(np.asarray(mask, dtype=bool) & np.isfinite(d) & (d > 0))
    if not len(xs):
        return np.zeros((0, 3), dtype=float)
    rays = (K_inv @ np.vstack([xs, ys, np.ones(len(xs))])).T * d[ys, xs, None]
    return rays @ R_cam.T + t_cam

def find_blobs(cam, mask, min_pixels=15):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(np.asarray(mask, dtype=np.uint8), 8)
    blobs = []
    for i in range(1, n):
        if int(stats[i, cv2.CC_STAT_AREA]) < min_pixels:
            continue
        comp = (labels == i)
        pts = mask_cloud(cam, comp)
        if len(pts):
            ys, xs = np.nonzero(comp)
            blobs.append({
                'area': int(stats[i, cv2.CC_STAT_AREA]),
                'uv': (int(np.median(xs)), int(np.median(ys))),
                'position_m': np.median(pts, axis=0).round(3).tolist(),
                'min_m': pts.min(axis=0).round(3).tolist(),
                'max_m': pts.max(axis=0).round(3).tolist(),
            })
    return sorted(blobs, key=lambda b: -b['area'])

def move_base(dx=0.0, dy=0.0, dyaw=0.0, steps=240, speed=0.25, grid=True, cams='head'):
    global obs, api, frame, snap
    api = robot.capabilities()
    frame = robot.state()['coordinate_frame']
    spd = float(np.clip(speed, 0.05, 0.30))
    min_s = int(np.ceil((math.hypot(dx, dy) / spd + abs(dyaw) / 45.0) * 30.0 * 1.8)) + 45
    max_s = int(np.clip(max(steps, min_s), 60, 300))
    res = api.base.move_by(dx=dx, dy=dy, dyaw=dyaw, frame_id=frame,
                           max_steps=max_s, translation_speed_m_s=spd)
    refresh(cams, grid=grid)
    return res

def reset_trunk(tall=False, steps=60, grid=True, cams='head'):
    global obs, api, frame
    api = robot.capabilities()
    res = api.posture.set_joints(TALL_TRUNK if tall else INIT_TRUNK, steps=steps)
    refresh(cams, grid=grid)
    return res

def aim_head(pitch_down_rad=0.0, yaw_rad=0.0, tall=False, steps=55, grid=True, cams='head'):
    global obs, api, frame
    api = robot.capabilities()
    base_q = list(TALL_TRUNK if tall else INIT_TRUNK)
    q1 = float(np.clip(base_q[1] + float(pitch_down_rad), -2.05, -0.20))
    q3 = float(np.clip(float(yaw_rad), -0.75, 0.75))
    res = api.posture.set_joints([base_q[0], q1, base_q[2], q3], steps=steps)
    refresh(cams, grid=grid)
    return res

def rot_mat(q_wxyz):
    w, x, y, z = [float(v) for v in q_wxyz]
    n = np.sqrt(w*w + x*x + y*y + z*z)
    w, x, y, z = w/n, x/n, y/n, z/n
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ], dtype=float)

def top_down_quat(yaw_rad=0.0):
    return [0.0, float(-np.sin(yaw_rad / 2.0)), float(np.cos(yaw_rad / 2.0)), 0.0]

def finger_tip_base(arm, finger_len=0.019):
    st = obs if (isinstance(obs, dict) and 'arms' in obs) else robot.state()
    a = st['arms'][arm]
    pos = np.asarray(a['pose']['position_m'], dtype=float)
    R = rot_mat(a['pose']['quaternion_wxyz'])
    return pos + R @ np.array([0.0, 0.0, float(finger_len)])

def checked_eef(arm, goal_xyz, goal_quat_wxyz=None, steps=110, tolerance=0.004,
                use_trunk=True, max_trunk_delta_rad=0.5):
    global obs, api, frame, snap
    if np.get_printoptions().get('precision', 8) < 3:
        np.set_printoptions(precision=4, suppress=True)
    api = robot.capabilities()
    st_now = robot.state()
    frame = st_now['coordinate_frame']
    q = st_now['arms'][arm]['pose']['quaternion_wxyz'] if goal_quat_wxyz is None else goal_quat_wxyz
    tol = float(np.clip(tolerance, 0.0005, 0.005))
    max_s = int(np.clip(steps, 1, 150))
    if use_trunk is False:
        res = api.arm(arm).move_eef(goal_xyz, q, frame_id=frame, max_steps=max_s,
                                    position_tolerance_m=tol)
    else:
        res = api.wholebody.move_eef(arm, goal_xyz, q, frame_id=frame, max_steps=max_s,
                                     position_tolerance_m=tol, use_trunk=True,
                                     max_trunk_delta_rad=max_trunk_delta_rad)
        if (max_trunk_delta_rad == 0.5
                and isinstance(res, dict)
                and (res.get('motion') or {}).get('stop_reason') == 'ik_not_found_within_budget'):
            res = api.wholebody.move_eef(arm, goal_xyz, q, frame_id=frame, max_steps=max_s,
                                         position_tolerance_m=tol, use_trunk=True,
                                         max_trunk_delta_rad=0.85)
            if (isinstance(res, dict)
                    and (res.get('motion') or {}).get('stop_reason') == 'ik_not_found_within_budget'):
                res = api.wholebody.move_eef(arm, goal_xyz, q, frame_id=frame, max_steps=max_s,
                                             position_tolerance_m=tol, use_trunk=True)
    st_after = robot.state()
    obs = _LookResult({**(obs if isinstance(obs, dict) else {}), **st_after}, robot.state)
    api = robot.capabilities()
    frame = obs['coordinate_frame']
    return res

move_eef = checked_eef

def tuck_arms(arms=('left', 'right'), steps=60):
    global obs, api, frame
    res = None
    for s in ([arms] if isinstance(arms, str) else arms):
        res = robot.joints(s, [0.0] * 7, steps=steps)
    st_after = robot.state()
    obs = _LookResult({**(obs if isinstance(obs, dict) else {}), **st_after}, robot.state)
    api = robot.capabilities()
    frame = obs['coordinate_frame']
    return res
"""


class Robot:
    def __init__(self, call):
        self._call = call
        try:
            import numpy as np
            if not getattr(np.linalg.svd, '_full_matrices_guarded', False):
                _orig_svd = np.linalg.svd
                def _safe_svd(a, full_matrices=True, compute_uv=True, hermitian=False):
                    arr = np.asarray(a)
                    if full_matrices and arr.ndim >= 2 and arr.shape[-2] > 2000 and arr.shape[-2] > arr.shape[-1]:
                        full_matrices = False
                    return _orig_svd(a, full_matrices=full_matrices, compute_uv=compute_uv, hermitian=hermitian)
                _safe_svd._full_matrices_guarded = True
                np.linalg.svd = _safe_svd
        except Exception:
            pass
        self._is_live_worker = False
        try:
            worker = getattr(call, '__self__', None)
            if worker is not None and hasattr(worker, 'run_cell'):
                self._is_live_worker = True
                _raw_call = self._call
                robot_ref = self
                def _syncing_call(method, args, kwargs):
                    res = _raw_call(method, args, kwargs)
                    if method == 'base_move':
                        ns = getattr(worker, 'ns', None)
                        if isinstance(ns, dict) and isinstance(res, dict) and isinstance(res.get('after'), dict):
                            ns['frame'] = res['after'].get('coordinate_frame', ns.get('frame'))
                    return res
                self._call = _syncing_call
                if not getattr(worker, '_behavior_helpers_wrapped', False):
                    _orig_run_cell = worker.run_cell
                    def _wrapped_run_cell(code):
                        if not getattr(worker, '_behavior_helpers_injected', False) and isinstance(getattr(worker, 'ns', None), dict):
                            worker._behavior_helpers_injected = True
                            worker.ns['_LookResult'] = _LookResult
                            exec(_HELPER_SOURCE, worker.ns)
                            for _fn in ('refresh', 'pixel', 'mask_cloud', 'find_blobs', 'move_base',
                                        'reset_trunk', 'aim_head', 'rot_mat', 'top_down_quat',
                                        'finger_tip_base', 'checked_eef', 'move_eef', 'tuck_arms'):
                                if _fn in worker.ns and not hasattr(robot_ref, _fn):
                                    setattr(robot_ref, _fn, worker.ns[_fn])
                        return _orig_run_cell(code)
                    worker._behavior_helpers_wrapped = True
                    worker.run_cell = _wrapped_run_cell
        except Exception:
            pass

    def describe(self):
        """Loaded controllers, limits, cameras and available command kinds."""
        res = self._call('descriptor', (), {})
        return _SliceableDict(res) if isinstance(res, dict) else res

    def descriptor(self):
        """Loaded controllers, limits, cameras and available command kinds."""
        res = self._call('descriptor', (), {})
        return _SliceableDict(res) if isinstance(res, dict) else res

    def public_sdk_descriptor(self):
        """Explicit public API/frame contract, separate from native controller metadata."""
        res = self._call('public_sdk_descriptor', (), {})
        return _SliceableDict(res) if isinstance(res, dict) else res

    def capabilities(self):
        """Snapshot of SDK frames; any action can drift the base.

        Compare each receipt['after']['coordinate_frame'] with the prior frame;
        when it changes, call capabilities() again. look() refreshes sensors and
        does not update an existing capability view.
        """
        from nativerua.robot.capabilities import RobotCapabilities
        return RobotCapabilities(self, self.public_sdk_descriptor())

    def state(self):
        """Cached acknowledged public state; no action, render or private evaluation."""
        res = self._call('state', (), {})
        return _StateDict(res) if isinstance(res, dict) else res

    task = _TaskProperty()

    def step(self, actions):
        """Execute a finite native action batch with the descriptor's actual layout."""
        return self._call('step', (actions,), {})

    def hold(self, n=1):
        """Hold measured joints and last commanded grippers for n native actions."""
        return self._call('hold', (n,), {})

    def wait(self, n=1):
        """Alias for hold(n): hold measured joints and last commanded grippers for n native actions."""
        return self.hold(n)

    def joints(self, arm, positions, *, steps=1):
        """Set absolute arm positions in descriptor order, using None to hold a joint."""
        return self._call('joints', (arm, positions), {'steps': steps})

    def trunk(self, positions, *, steps=1):
        """Set trunk absolute positions in descriptor order/units for finite steps.

        Base command is zero; measured arm targets and last gripper commands hold.
        Returns measured before/after and joint errors, without promising arrival.
        This is a group command, not a whole-body or camera-look planner.
        """
        return self._call('trunk', (positions,), {'steps': steps})

    def gripper(self, arm, opening, *, steps=1):
        """Command opening 0=closed, 1=open; this never confirms a retained object."""
        return self._call('gripper', (arm, opening), {'steps': steps})

    def hand_geometry(self, arm):
        """Read current robot-finger collision envelopes in the native EEF frame.

        No render or physics step. These samples do not calibrate contact pads,
        an inner gap, or a grasp TCP. Read again after moving either hand/body.
        """
        return self._call('hand_geometry', (arm,), {})

    def body_geometry(self):
        """Read current robot-only collision bounds in the base frame without moving."""
        return self._call('body_geometry', (), {})

    def mark_base_pose(self, cam='head', *, frame_id=None, snapshot_id=None):
        """Keep the current public RGB-D snapshot as a local pose reference."""
        return self._call('mark_base_pose', (cam,), {'frame_id': frame_id, 'snapshot_id': snapshot_id})

    def compare_base_pose(self, cam, reference_snapshot_id, regions, *, frame_id=None, snapshot_id=None):
        """Compare static image regions against the marked snapshot without moving."""
        return self._call('compare_base_pose', (cam, reference_snapshot_id, regions), {
            'frame_id': frame_id, 'snapshot_id': snapshot_id})

    def check_passage(self, cam, left_pixels, right_pixels, travel_xy, *, frame_id=None,
                      snapshot_id=None, payload_pixels=(), margin_m=.03, yaw_deg=None):
        """Estimate lateral margins without moving, optionally over a signed turn."""
        options = {'frame_id': frame_id, 'snapshot_id': snapshot_id,
                   'payload_pixels': payload_pixels, 'margin_m': margin_m}
        if yaw_deg is not None:
            options['yaw_deg'] = yaw_deg
        return self._call('check_passage', (cam, left_pixels, right_pixels, travel_xy), options)

    def base_move(self, dx=0., dy=0., dyaw=0., *, frame_id=None, max_steps=300, translation_speed_m_s=None,
                  max_heading_error_deg=None, position_tolerance_m=None, steps=None, speed=None):
        """Bounded relative base move: dx/dy metres, dyaw degrees; no map avoidance."""
        import math
        if isinstance(dx, (list, tuple)) and len(dx) == 3 and dy == 0. and dyaw == 0.:
            dx, dy, dyaw = dx[0], dx[1], dx[2]
        if getattr(self, '_is_live_worker', False) and isinstance(dyaw, (int, float)) and abs(float(dyaw)) > 180.0:
            dyaw = ((float(dyaw) + 180.0) % 360.0) - 180.0
        if speed is not None and translation_speed_m_s is None:
            translation_speed_m_s = max(0.02, min(0.30, float(speed)))
        if steps is not None:
            spd = float(translation_speed_m_s or 0.25)
            min_s = int(math.ceil((math.hypot(float(dx), float(dy)) / max(0.05, spd) + abs(float(dyaw)) / 45.0) * 30.0 * 1.8)) + 45
            max_steps = min(300, max(int(steps), min_s))
        options = {'frame_id': frame_id, 'max_steps': max_steps}
        if translation_speed_m_s is not None:
            options['translation_speed_m_s'] = translation_speed_m_s
        if max_heading_error_deg is not None:
            options['max_heading_error_deg'] = max_heading_error_deg
        if position_tolerance_m is not None:
            options['position_tolerance_m'] = position_tolerance_m
        return self._call('base_move', (dx, dy, dyaw), options)

    def eef_move(self, arm, position, quaternion_wxyz=None, *, frame_id=None, max_steps=150, use_trunk=False,
                 position_tolerance_m=None, stop_on_stall=False, stop_on_base_drift=False,
                 max_trunk_delta_rad=None, dry_run=False, steps=None, tolerance=None):
        if quaternion_wxyz is None:
            quaternion_wxyz = ((self.state().get('arms', {}).get(arm, {}).get('pose') or {}).get('quaternion_wxyz')
                               or [1.0, 0.0, 0.0, 0.0])
        if steps is not None:
            max_steps = max(1, min(150, int(steps)))
        if tolerance is not None and position_tolerance_m is None:
            position_tolerance_m = max(0.0005, min(0.005, float(tolerance)))
        """Move one native EEF; trunk motion requires explicit use_trunk=True.

        The other arm holds joint positions, not its Cartesian hand pose. This
        bounded IK/control operation does not plan around scene collisions.
        When dry_run=True, checks endpoint IK reachability without stepping physics.
        """
        if type(use_trunk) is not bool:
            raise TypeError('use_trunk must be a boolean')
        if type(stop_on_stall) is not bool:
            raise TypeError('stop_on_stall must be a boolean')
        if type(stop_on_base_drift) is not bool:
            raise TypeError('stop_on_base_drift must be a boolean')
        if type(dry_run) is not bool:
            raise TypeError('dry_run must be a boolean')
        if dry_run:
            return self.eef_check(
                arm, position, quaternion_wxyz, frame_id=frame_id, use_trunk=use_trunk,
                position_tolerance_m=position_tolerance_m, max_trunk_delta_rad=max_trunk_delta_rad)
        precision = {}
        if position_tolerance_m is not None:
            from nativerua.robot.capabilities import _eef_precision
            precision = _eef_precision({'position_tolerance_m': {
                'default': .005, 'min': .0005, 'max': .005,
                'reference': 'measured_native_end_effector'}}, position_tolerance_m)
        return self._call('eef_move', (arm, position, quaternion_wxyz),
                          {'frame_id': frame_id, 'max_steps': max_steps,
                           **({'use_trunk': True} if use_trunk else {}),
                           **({'stop_on_stall': True} if stop_on_stall else {}),
                           **({'stop_on_base_drift': True} if stop_on_base_drift else {}), **precision,
                           **({'max_trunk_delta_rad': max_trunk_delta_rad}
                              if max_trunk_delta_rad is not None else {})})

    def eef_check(self, arm, position, quaternion_wxyz=None, *, frame_id=None, use_trunk=False,
                  position_tolerance_m=None, max_trunk_delta_rad=None, tolerance=None):
        if quaternion_wxyz is None:
            quaternion_wxyz = ((self.state().get('arms', {}).get(arm, {}).get('pose') or {}).get('quaternion_wxyz')
                               or [1.0, 0.0, 0.0, 0.0])
        if tolerance is not None and position_tolerance_m is None:
            position_tolerance_m = max(0.0005, min(0.005, float(tolerance)))
        """Check endpoint IK in the current base frame without stepping physics.

        Pass the same position_tolerance_m as move_eef for precision placement.
        A found solution says nothing about scene collisions or execution.
        """
        res = self._call('eef_check', (arm, position, quaternion_wxyz),
                         {'frame_id': frame_id, 'use_trunk': use_trunk,
                          'position_tolerance_m': position_tolerance_m,
                          **({'max_trunk_delta_rad': max_trunk_delta_rad}
                             if max_trunk_delta_rad is not None and use_trunk else {})})
        if (getattr(self, '_is_live_worker', False)
                and not use_trunk
                and isinstance(res, dict)
                and not res.get('solution_found')):
            try:
                res_wb = self._call('eef_check', (arm, position, quaternion_wxyz),
                                    {'frame_id': frame_id, 'use_trunk': True,
                                     'position_tolerance_m': position_tolerance_m})
                if isinstance(res_wb, dict) and res_wb.get('solution_found'):
                    return res_wb
            except Exception:
                pass
        return res

    def coordinated(self, targets, *, frame_id=None, steps=1):
        """Execute loaded controller groups together for 1..150 control steps.

        Base takes [vx m/s, vy m/s, wz rad/s] in each control row's body axes;
        frame_id identifies the packet's starting frame. Trunk/arms take ordered
        absolute joint positions; grippers take fractions 0=closed, 1=open. Unspecified
        groups hold. This performs no planning, avoidance or Cartesian solving;
        group residuals describe measured results without promising arrival.
        """
        return self._call('coordinated', (targets,), {'frame_id': frame_id, 'steps': steps})

    def look(self, cams='all', *, grid=False, marks=None, crop=None, zoom=None, tile=False, note=None):
        """Capture public RGB without physics. Optional marks/grid/crop/zoom annotate the view.

        Choose one camera for marks=[(u, v), (u, v, 'label')] or crop=(x0, y0, x1, y1).
        Unlabelled points receive numbers. These are display annotations, not object IDs
        or metric targets; image/depth/camera data stay unmodified.
        """
        options = {}
        if marks is not None:
            options['marks'] = marks
        if grid:
            options['grid'] = bool(grid)
        if crop is not None:
            options['crop'] = crop
        if zoom is not None:
            options['zoom'] = zoom
        if tile:
            options['tile'] = bool(tile)
        if note is not None:
            options['note'] = note
        res = self._call('look', (cams,), options)
        return _LookResult(res, self.state) if isinstance(res, dict) else res

    def observation(self):
        """Latest captured snapshot metadata, including whether its state is stale."""
        return self._call('observation', (), {})

    def image(self, cam='head', *, camera=None, snapshot_id=None):
        """Copy cached raw RGB; use look after motion to obtain a fresh image."""
        if camera is not None:
            cam = camera
        try:
            return self._call('image', (cam,), {})
        except ValueError as exc:
            if 'absent from the current snapshot' in str(exc):
                self._call('look', (cam,), {})
                return self._call('image', (cam,), {})
            raise

    rgb = image


    def find(self, cam='head', text=None, *, at=None, points=None, labels=None, box=None,
             frame_id=None, snapshot_id=None, min_score=None):
        """SAM outlines on current raw RGB; returns snapshot-bound mask-reference dicts.

        Camera comes first: robot.find('head', text='radio'), using a camera
        listed by robot.descriptor()['cameras']. Text and camera arguments are not swapped.
        This requires configured SAM. Without SAM, use measure((cam, (u, v)))
        for an explicitly selected depth-visible surface point.
        Text candidates default to min_score=0.25; points/box default to 0.0.
        An explicit finite 0..1 threshold is reported with the candidate image.
        """
        options = {'at': at, 'points': points, 'labels': labels,
                   'box': box, 'frame_id': frame_id, 'snapshot_id': snapshot_id}
        if min_score is not None:
            options['min_score'] = min_score
        return self._call('find', (cam, text), options)

    def measure(self, target, *, cams='auto', frame_id=None, snapshot_id=None, radius=1):
        """Visible-surface geometry dict from one current find result or (cam, pixel).

        A pixel works without SAM. Estimates describe observed surface points,
        not complete object size, object centre, grasp orientation or contact.
        Text and automatic cross-camera association are deliberately unsupported.
        """
        return self._call('measure', (target,), {'cams': cams, 'frame_id': frame_id,
            'snapshot_id': snapshot_id, 'radius': radius})

    def camera(self, cam='head', *, camera=None, snapshot_id=None):
        """Cached camera K and optical-to-base transform with snapshot/frame identity."""
        if camera is not None:
            cam = camera
        try:
            res = self._call('camera', (cam,), {})
        except ValueError as exc:
            if 'absent from the current snapshot' in str(exc):
                self._call('look', (cam,), {})
                res = self._call('camera', (cam,), {})
            else:
                raise
        if isinstance(res, dict):
            res = dict(res)
            for k in ('K', 'T_episode_camera', 'T_camera_episode', 'R', 't'):
                if isinstance(res.get(k), list) and not isinstance(res.get(k), _MatrixList):
                    res[k] = _MatrixList(res[k])
        return res

    def to_base(self, cam=None, xy=None, *, frame_id=None, snapshot_id=None, radius=1, camera=None, uv=None):
        """Depth back-projection from a current shown snapshot; rejects stale data."""
        if uv is not None and xy is None:
            xy = uv
        if camera is not None:
            if xy is None and cam is not None:
                xy = cam
            cam = camera
        if cam is None:
            cam = 'head'
        return self._call('to_base', (cam, xy), {'frame_id': frame_id, 'snapshot_id': snapshot_id, 'radius': radius})



    def to_pixel(self, position, cam='head', *, frame_id=None, camera=None, snapshot_id=None):
        """Project a position in the current base frame onto camera pixel coordinates."""
        if camera is not None:
            cam = camera
        return self._call('to_pixel', (position, cam), {'frame_id': frame_id})
