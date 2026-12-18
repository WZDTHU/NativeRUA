"""Official LIBERO/Panda OSC binding; no task policy lives in this module.

The pad-centre OSC conversion follows Uni's MIT-licensed osc.py (2026,
uni-robot-agent contributors), with a full canonical-axis transform added here.
See docs/libero.md for source paths and the native protocol.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
import uuid

import numpy as np
from scipy.spatial.transform import Rotation

from nativerua.adapters._common import arm as A
from nativerua.adapters._common.armserver import Refused
from nativerua.adapters.libero.server import Server


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _array_digest(value):
    return _digest(np.asarray(value, dtype="<f8").tobytes())


def _json_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False); handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(descriptor)
    finally: os.close(descriptor)


def _rotation(quaternion):
    value = np.asarray(quaternion, dtype=float)
    if value.shape != (4,) or not np.isfinite(value).all() or abs(np.linalg.norm(value) - 1) > 1e-4:
        raise ValueError("quaternion_wxyz must be a finite unit quaternion")
    return Rotation.from_quat(value[[1, 2, 3, 0]]).as_matrix()


def _quaternion(matrix):
    q = Rotation.from_matrix(matrix).as_quat()[[3, 0, 1, 2]]
    return (q if q[0] >= 0 else -q).tolist()


def _pose(position, rotation):
    return {"position_m": np.asarray(position, dtype=float).tolist(), "quaternion_wxyz": _quaternion(rotation)}


def _pose_matrix(pose):
    position = np.asarray(pose["position_m"], dtype=float)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("position_m must be a finite 3-vector")
    result = np.eye(4)
    result[:3, :3] = _rotation(pose["quaternion_wxyz"])
    result[:3, 3] = position
    return result


def _module(name):
    """Support the two explicit upstream packaging layouts, without vendoring."""
    try:
        return importlib.import_module("libero." + name)
    except ModuleNotFoundError as error:
        # A dependency error inside an existing module is not a packaging choice.
        if error.name not in {"libero." + name, "libero", "libero." + name.split(".")[0]}:
            raise
        return importlib.import_module("libero.libero." + name)


def _libero_paths():
    package = importlib.import_module("libero")
    if hasattr(package, "get_libero_path"):
        return package.get_libero_path
    utils = _module("utils")
    if hasattr(utils, "get_libero_path"):
        return utils.get_libero_path
    return importlib.import_module("libero.libero").get_libero_path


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


class WorldDeltaOSCView:
    """Read-only compatibility view: this installed OSC accepts world-frame deltas."""
    def __init__(self, controller):
        if not getattr(controller, 'use_delta', True) or getattr(controller, 'input_ref_frame', 'world') != 'world':
            raise ValueError('Hexa LIBERO requires the validated world-delta OSC binding')
        self.controller = controller
        self.input_type = 'delta'
        self.origin_ori = np.eye(3)

    def __getattr__(self, name):
        return getattr(self.controller, name)


class PandaArm(A.Arm):
    def action(self, arm6, grip, **extra):
        return np.r_[arm6, grip]


class LiberoSimBinding:
    """Hexa's simulator readings, sourced from the already reset native Backend."""
    def __init__(self, backend):
        self.backend = backend
        wrapped = backend.env.sim
        self.model, self.data = wrapped.model._model, wrapped.data._data
        self.site_id = backend.site
        self.link0_id = int(wrapped.model.body_name2id('robot0_link0'))
        self.shoulder_id = int(wrapped.model.body_name2id('robot0_link2'))
        self.to_start = np.linalg.inv(self.body_world('robot0_base'))
        self.arm_qpos = np.asarray(backend.robot._ref_joint_pos_indexes, dtype=int)
        self.arm_dof = np.asarray(backend.robot._ref_joint_vel_indexes, dtype=int)
        ids = [int(np.flatnonzero(self.model.jnt_qposadr == address)[0]) for address in self.arm_qpos]
        self.arm_limits = self.model.jnt_range[ids].copy()
        self.finger_qpos = np.asarray(backend.robot._ref_gripper_joint_pos_indexes, dtype=int)
        self.finger_dof = np.asarray(backend.robot._ref_gripper_joint_vel_indexes, dtype=int)
        self.latest_snapshot = None
        self.observations = []

    @property
    def steps(self):
        return self.backend.native_actions if self.backend.budget_includes_settle else self.backend.policy_actions

    @property
    def over(self):
        return bool(self.backend.terminal or self.backend.final_result is not None)

    def status(self):
        # The native grader remains private, even though upstream accepts a success field.
        return {'step': self.steps, 'horizon': self.backend.max_actions, 'over': self.over}

    def step(self, action):
        if self.over:
            return False
        self.backend._native_step(np.asarray(action, dtype=float))
        return not self.over

    def body_world(self, name):
        index = int(self.backend.env.sim.model.body_name2id(name))
        result = np.eye(4)
        result[:3, :3] = self.data.xmat[index].reshape(3, 3)
        result[:3, 3] = self.data.xpos[index]
        return result

    def body(self, index):
        result = np.eye(4)
        result[:3, :3] = self.data.xmat[index].reshape(3, 3)
        result[:3, 3] = self.data.xpos[index]
        return self.to_start @ result

    def site_pose(self):
        return self.to_start @ self.backend._native_pose()

    def tcp(self):
        result = self.site_pose()
        result[:3, :3] = result[:3, :3] @ A.PANDA_SITE_TO_TOOL
        return result

    def link0(self):
        return self.body(self.link0_id)

    def shoulder(self):
        return self.body(self.shoulder_id)[:3, 3]

    def finger_width(self):
        q = self.data.qpos[self.finger_qpos]
        return float(q[0] - q[1])

    def finger_speed(self):
        v = self.data.qvel[self.finger_dof]
        return float(abs(v[0] - v[1]))

    def arm_joints(self):
        return self.data.qpos[self.arm_qpos].copy()

    def proprio(self):
        return {'tcp': self.tcp(), 'width': self.finger_width(), 'joints': self.arm_joints()}

    def observe(self, cams=None, robot_mask=True, depth=None):
        import mujoco
        aliases = {'agentview': 'agentview', 'wrist': 'robot0_eye_in_hand'}
        selected = list(cams or aliases)
        if set(selected) - aliases.keys():
            raise Refused('Camera must be agentview or wrist')
        arrays = {}
        native_cameras = [aliases[name] for name in selected]
        snapshot = self.backend.capture(native_cameras, _arrays=arrays)
        if (set(arrays) != set(native_cameras) or set(snapshot['frames']) != set(native_cameras)
                or snapshot['state_version'] != self.backend.version
                or snapshot['physics_frame'] != self.backend.physics_substeps):
            raise RuntimeError('infrastructure_failure: capture arrays do not match the current sensor evidence')
        result = {'step': self.steps, 'images': {}, 'depth': {}, 'robot': {}, 'cameras': {}, 'proprio': self.proprio()}
        public_to_arm = self.to_start @ np.linalg.inv(self.backend.episode_from_world)
        robot_geoms = []
        prefixes = (self.backend.robot.robot_model.naming_prefix, self.backend.gripper.naming_prefix)
        for index, body_id in enumerate(self.model.geom_bodyid):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, int(body_id)) or ''
            if name.startswith(prefixes):
                robot_geoms.append(index)
        before = float(self.data.time)
        use_depth = bool(self.backend.depth_enabled if depth is None else (self.backend.depth_enabled and depth))
        for name in selected:
            frame = snapshot['frames'][aliases[name]]
            if use_depth and not frame.get('depth_path'):
                raise Refused('Hexa LIBERO RGB-D host requires the declared native depth profile')
            k = np.asarray(frame['K'], float)
            if not np.isclose(k[0, 0], k[1, 1]):
                raise Refused('This upstream RGB-D host requires equal camera focal lengths')
            img_arr, d_arr = arrays[aliases[name]]
            result['images'][name] = img_arr
            if use_depth and d_arr is not None:
                result['depth'][name] = d_arr
            optical = public_to_arm @ np.asarray(frame['T_episode_camera'], float)
            result['cameras'][name] = {'pose': optical @ np.diag([1., -1., -1., 1.]),
                                       'k': k, 'focal': float(k[0, 0]), 'width': frame['width'], 'height': frame['height']}
            if robot_mask:
                seg = self.backend.env.sim.render(width=frame['width'], height=frame['height'],
                                                 camera_name=aliases[name], segmentation=True)[::-1]
                result['robot'][name] = (seg[..., 0] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[..., 1], robot_geoms)
        if float(self.data.time) != before:
            raise RuntimeError('infrastructure_failure: robot-mask capture advanced physics')
        if (snapshot['state_version'] != self.backend.version
                or snapshot['physics_frame'] != self.backend.physics_substeps):
            raise RuntimeError('infrastructure_failure: native state changed during sensor observation')
        self.latest_snapshot = snapshot
        self.observations.append(snapshot)
        return result


class Backend:
    MUTATIONS = {'goto', 'arc', 'push_arc', 'home', 'gripper', 'wait'}
    READS = {'open', 'observe', 'state', 'reach'}
    def __init__(self, spec, artifacts):
        self.spec = copy.deepcopy(spec)
        self.options = spec.get("backend", {})
        # Old robosuite validates this index against the literal CUDA mask at
        # import. Resolve EGL identity separately, then set it before creation.
        os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)
        self.protocol = spec.get("protocol", {})
        self.artifacts = Path(artifacts).resolve()
        self.artifacts.mkdir(parents=True, exist_ok=True)
        self.episode_id = str(spec.get("episode_id") or uuid.uuid4().hex)
        self.cameras = list(self.options.get("cameras", ["agentview", "robot0_eye_in_hand"]))
        if not self.cameras or len(set(self.cameras)) != len(self.cameras):
            raise ValueError("Configure unique LIBERO camera names")
        self.width = int(self.options.get("width", 256))
        self.height = int(self.options.get("height", 256))
        self.depth_enabled = bool(self.options.get("depth", False))
        self.control_dt = 1 / float(self.options.get("control_hz", 20))
        self.max_actions = int(self.protocol.get("max_native_actions", 220))
        self.settle_steps = int(self.protocol.get("settle_steps", 10))
        if self.max_actions <= 0 or self.settle_steps < 0:
            raise ValueError("Invalid action budget or settle_steps")
        self.stop_on_success = bool(self.protocol.get("stop_on_native_success", True))
        self.budget_includes_settle = bool(self.protocol.get("budget_includes_settle", False))
        self.env = None
        self.ready = False
        self.closed = False
        self.final_result = None
        self.fault = None
        self.receipts = {}
        self.native_trace = []  # Host validation only; never returned by actor RPC.
        self.snapshot_number = 0
        self.version = 0
        self.native_actions = 0
        self.policy_actions = 0
        self.physics_substeps = 0
        self.terminal = False
        self.terminal_reason = None
        self.origin_time = 0.0
        self.binding = {"profile": "panda_osc_pad_center_v1", "calibration_pending": True}
        self._load_task()

    def _load_task(self):
        task_spec = self.spec.get("task", {})
        force_pkg = str(task_spec.get("libero_pkg") or os.environ.get("NATIVERUA_FORCE_LIBERO_PKG") or "").strip()
        if force_pkg:
            resolved_pkg = str(Path(force_pkg).resolve())
            sys.path[:] = [resolved_pkg] + [
                p for p in sys.path
                if p != resolved_pkg and not ("LIBERO-PRO" in p and "LIBERO-PRO" not in resolved_pkg)
            ]
            for mod_name in [k for k in list(sys.modules) if k == "libero" or k.startswith("libero.")]:
                del sys.modules[mod_name]
        self.suite_name = str(task_spec.get("suite", "libero_spatial"))
        self.task_id = int(task_spec.get("task_id", 0))
        if task_spec.get("bddl_path"):
            raw_bddl = str(task_spec["bddl_path"])
            self.bddl_path = Path(raw_bddl)
            phys = Path(raw_bddl.split("_view_")[0] + ".bddl") if ("_view_" in raw_bddl and "_initstate_" in raw_bddl) else self.bddl_path
            self.physical_bddl_path = phys.resolve()
            if not self.physical_bddl_path.is_file():
                raise FileNotFoundError(self.physical_bddl_path)
            self.default_init_path = Path(task_spec["init_path"]).resolve() if task_spec.get("init_path") else None
            lang = task_spec.get("language")
            if not lang:
                bddl_utils = _module("envs.bddl_utils")
                lang = bddl_utils.get_problem_info(str(self.physical_bddl_path))["language_instruction"]
            self.instruction = str(lang)
            t_name = str(task_spec.get("task_name") or self.bddl_path.stem)
            self.task = type("_DirectTask", (), {"name": t_name, "language": self.instruction})()
            self.native_source = str(Path(_module("envs.env_wrapper").__file__).resolve())
            return
        benchmark = _module("benchmark")
        suites = benchmark.get_benchmark_dict()
        if self.suite_name not in suites:
            raise ValueError(f"Unknown LIBERO suite {self.suite_name!r}")
        self.suite = suites[self.suite_name](task_order_index=int(task_spec.get("task_order_index", 0)))
        if not 0 <= self.task_id < self.suite.get_num_tasks():
            raise ValueError("LIBERO task_id out of range")
        self.task = self.suite.get_task(self.task_id)
        if task_spec.get("task_name") and task_spec["task_name"] != self.task.name:
            raise ValueError("Resolved task name does not match task_name")
        get_path = _libero_paths()
        self.bddl_path = Path(get_path("bddl_files")) / self.task.problem_folder / self.task.bddl_file
        self.default_init_path = Path(get_path("init_states")) / self.task.problem_folder / self.task.init_states_file
        if not self.bddl_path.is_file():
            raise FileNotFoundError(self.bddl_path)
        self.instruction = str(self.task.language)
        self.native_source = str(Path(benchmark.__file__).resolve())

    def _make_env(self):
        from nativerua.adapters._common.egl import egl_admission
        admission = egl_admission(self.options['gpu_uuid'], self.artifacts)
        envs = _module("envs")
        os.environ['MUJOCO_EGL_DEVICE_ID'] = str(admission['egl_index'])
        kwargs = dict(
            bddl_file_name=str(self.bddl_path), robots=["Panda"], controller="OSC_POSE",
            camera_names=self.cameras, camera_heights=self.height, camera_widths=self.width,
            camera_depths=self.depth_enabled, control_freq=round(1 / self.control_dt),
            horizon=int(self.protocol.get("native_horizon", 1000)),
            ignore_done=False, initialization_noise=None,
        )
        kwargs['render_gpu_device_id'] = admission['egl_index']
        self.env = envs.OffScreenRenderEnv(**kwargs)

    def describe(self):
        capabilities = ["arm.pose", "gripper.scalar", "observations.temporal", "camera.calibrated"]
        if self.depth_enabled:
            capabilities.append("sensor.depth")
        return {
            "benchmark": "libero", "instruction": self.instruction,
            "control_dt_s": self.control_dt,
            "arms": [{"arm_id": "arm0", "ownership": "policy", "robot": "Panda",
                      "tcp": "nominal finger-pad centre; +Z approach, +X closing",
                      "gripper": {"opening_range_m": [0.0, 0.08], "command_range": [0.0, 1.0]}}],
            "cameras": [{"camera_id": name, "width": self.width, "height": self.height,
                         "has_depth": self.depth_enabled, "has_calibration": True} for name in self.cameras],
            "capabilities": capabilities, "binding": copy.deepcopy(self.binding),
            "protocol": {"max_native_actions": self.max_actions, "settle_steps": self.settle_steps,
                         "budget_includes_settle": self.budget_includes_settle,
                         "stop_on_native_success": self.stop_on_success},
        }

    def reset(self, init_ref=None):
        if self.closed or self.ready:
            raise RuntimeError("One reset per native worker; create a new episode worker to reset")
        init = copy.deepcopy(self.spec.get("init", {}))
        if init_ref is not None:
            init.update(init_ref)
        if "index" not in init:
            raise ValueError("LIBERO init requires an explicit zero-based index")
        index = int(init["index"])
        seed = int(init.get("seed", 0))
        path = Path(init.get("path", self.default_init_path)).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        init_sha = _digest(path.read_bytes())
        if init.get("sha256") and init["sha256"] != init_sha:
            raise ValueError("LIBERO init file SHA mismatch")
        phys_bddl = getattr(self, "physical_bddl_path", self.bddl_path)
        bddl_sha = _digest(phys_bddl.read_bytes())
        if self.spec.get("task", {}).get("bddl_sha256") not in {None, bddl_sha}:
            raise ValueError("LIBERO BDDL file SHA mismatch")
        source_xml = source_model_sha = None
        if init.get("format") == "libero-demo-pack/v1":
            from .demonstration import read_start, resolve_assets
            requested, source_xml, source_model_sha = read_start(
                path, index, self.suite_name, self.bddl_path.name)
        else:
            import torch
            states = torch.load(str(path), map_location="cpu", weights_only=False)
            if hasattr(states, "ndim") and states.ndim == 1:
                states = states.reshape(1, -1)
            elif isinstance(states, np.ndarray) and states.ndim == 1:
                states = states.reshape(1, -1)
            if not 0 <= index < len(states):
                raise ValueError(f"LIBERO init index {index} out of range (len={len(states)})")
            requested = np.asarray(states[index], dtype=np.float64)
        self._make_env()
        self.env.seed(seed)
        self.env.reset()
        if source_xml is not None:
            self.env.reset_from_xml_string(resolve_assets(source_xml, _libero_paths()("assets")))
            self.env.sim.reset()
        self.env.set_init_state(requested)
        actual = np.asarray(self.env.get_sim_state(), dtype=np.float64)
        allow_tol = bool(init.get("allow_state_tolerance", False))
        if not np.array_equal(requested, actual):
            if not allow_tol:
                raise RuntimeError("LIBERO requested init differs from the actual loaded MuJoCo state")
            if requested.shape != actual.shape or not np.allclose(requested, actual, atol=1e-4, rtol=1e-4):
                if "_initstate_" not in str(self.bddl_path):
                    raise RuntimeError(f"LIBERO init state mismatch max_diff={np.max(np.abs(requested - actual)):.6f}")
        self.origin_time = float(self.env.sim.data.time)
        self._register_binding()
        self.ready = True
        initial = self.read_state()["arms"]["arm0"]
        self.target = {"arm_id": "arm0", "pose": initial["pose"],
                       "opening_fraction": initial["opening_fraction"]}
        self.init_identity = {
            "suite": self.suite_name, "task_id": self.task_id, "task_name": self.task.name,
            "bddl_path": str(self.bddl_path.resolve()), "bddl_sha256": bddl_sha,
            "init_path": str(path), "init_file_sha256": init_sha, "init_index": index, "seed": seed,
            "requested_state_sha256": _array_digest(requested),
            "actual_loaded_state_sha256": _array_digest(actual), "exact_state_match": True,
            "native_source": self.native_source,
            "model_xml_sha256": _digest(self.env.sim.model.get_xml().encode()),
        }
        if source_model_sha is not None:
            self.init_identity["demonstration_model_sha256"] = source_model_sha
        # Official warmup is a zero OSC command and open gripper, with every
        # native action counted separately from the policy horizon.
        for _ in range(self.settle_steps):
            if self.terminal:
                break
            self._native_step(np.array([0, 0, 0, 0, 0, 0, -1.0]), settling=True)
        current = self.read_state()["arms"]["arm0"]
        self.target = {"arm_id": "arm0", "pose": current["pose"],
                       "opening_fraction": current["opening_fraction"]}
        self.init_identity.update(actual_settle_steps=self.native_actions,
                                  settled_state_sha256=_array_digest(self.env.get_sim_state()))
        (self.artifacts / "init_identity.json").write_text(json.dumps(self.init_identity, indent=2) + "\n")
        return {"state": self.read_state(), "init_identity": copy.deepcopy(self.init_identity),
                "descriptor": self.describe()}

    def _register_binding(self):
        if len(self.env.robots) != 1:
            raise ValueError("This LIBERO binding admits exactly one Panda")
        robot = self.env.robots[0]
        self.robot = robot
        self.gripper = robot.gripper
        self.controller = robot.controller
        self.site = int(robot.eef_site_id)
        if type(self.gripper).__name__ != "PandaGripper" or self.controller.name != "OSC_POSE":
            raise ValueError("Expected native PandaGripper with OSC_POSE")
        if hasattr(self.controller, "use_delta") and not self.controller.use_delta:
            raise ValueError("Expected delta OSC_POSE controller")
        if getattr(self.controller, "input_ref_frame", "world") != "world":
            raise ValueError("Expected world-frame OSC deltas")
        model = self.env.sim.model
        self.pad_ids = []
        for name in ("left_fingerpad", "right_fingerpad"):
            names = self.gripper.important_geoms[name]
            if isinstance(names, str):
                names = [names]
            self.pad_ids.append([int(model.geom_name2id(n)) for n in names])
        native = self._native_pose()
        centres = self._pad_centres()
        closing = native[:3, :3].T @ (centres[1] - centres[0])
        closing /= np.linalg.norm(closing)
        approach = np.array([0.0, 0.0, 1.0])  # Panda XML: hand→fingertips is native +Z.
        if abs(float(closing @ approach)) > 0.05:
            raise ValueError("Panda pad closing direction is inconsistent with native +Z approach")
        closing -= approach * (closing @ approach)
        closing /= np.linalg.norm(closing)
        self.native_from_tcp = np.eye(4)
        self.native_from_tcp[:3, :3] = np.column_stack((closing, np.cross(approach, closing), approach))
        self.native_from_tcp[:3, 3] = native[:3, :3].T @ (np.mean(centres, axis=0) - native[:3, 3])
        self.episode_from_world = np.asarray(self.options.get("T_episode_world", np.eye(4)), dtype=float)
        if self.episode_from_world.shape != (4, 4) or not np.isfinite(self.episode_from_world).all():
            raise ValueError("T_episode_world must be a finite 4x4 rigid transform")
        if not np.allclose(self.episode_from_world[3], [0, 0, 0, 1]):
            raise ValueError("Invalid homogeneous transform")
        rotation = self.episode_from_world[:3, :3]
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or np.linalg.det(rotation) < 0.999:
            raise ValueError("T_episode_world rotation must be proper orthonormal")
        self.binding = {
            "profile": "panda_osc_pad_center_v1", "calibration_pending": False,
            "T_native_tcp": self.native_from_tcp.tolist(),
            "T_episode_world": self.episode_from_world.tolist(),
            "tcp_translation_source": "mean registered left/right fingerpad geom centres at reset",
            "closing_axis_source": "registered left-to-right fingerpad centres in native EEF frame",
            "approach_axis_source": "native Panda XML hand-to-finger +Z",
            "native_eef_site_id": self.site,
            "native_controller": self.controller.name,
            "osc_input_min": np.asarray(self.controller.input_min).tolist(),
            "osc_input_max": np.asarray(self.controller.input_max).tolist(),
            "osc_output_min": np.asarray(self.controller.output_min).tolist(),
            "osc_output_max": np.asarray(self.controller.output_max).tolist(),
        }

    def _native_pose(self):
        result = np.eye(4)
        result[:3, :3] = np.asarray(self.env.sim.data.site_xmat[self.site]).reshape(3, 3)
        result[:3, 3] = self.env.sim.data.site_xpos[self.site]
        return result

    def _pad_centres(self):
        return [np.asarray(self.env.sim.data.geom_xpos[ids]).mean(axis=0) for ids in self.pad_ids]

    def _require_ready(self):
        if not self.ready or self.closed:
            raise RuntimeError("LIBERO episode has not been reset or is closed")

    def read_state(self):
        self._require_ready()
        tcp = self.episode_from_world @ self._native_pose() @ self.native_from_tcp
        grip_indices = self.robot._ref_gripper_joint_pos_indexes
        opening = float(np.clip(np.abs(self.env.sim.data.qpos[grip_indices]).sum() / 0.08, 0, 1))
        joints = np.asarray(self.env.sim.data.qpos[self.robot._ref_joint_pos_indexes]).tolist()
        sim_time = float(self.env.sim.data.time) - self.origin_time
        return {
            "episode_id": self.episode_id, "state_version": self.version, "sim_time_s": sim_time,
            "arms": {"arm0": {"pose": _pose(tcp[:3, 3], tcp[:3, :3]), "opening_fraction": opening,
                              "joints": joints}},
            "counters": {"native_actions": self.native_actions, "policy_native_actions": self.policy_actions,
                         "physics_substeps": self.physics_substeps, "sim_time_s": sim_time},
            "terminal": self.terminal,
        }

    def _validate_targets(self, targets):
        if not isinstance(targets, list):
            raise ValueError("targets must be a list")
        target = copy.deepcopy(self.target)
        seen = set()
        for entry in targets:
            if not isinstance(entry, dict) or set(entry) - {"arm_id", "pose", "opening_fraction"}:
                raise ValueError("Malformed arm target")
            if entry.get("arm_id") != "arm0" or entry["arm_id"] in seen:
                raise ValueError("Unknown or duplicate arm_id")
            seen.add(entry["arm_id"])
            if "pose" in entry:
                _pose_matrix(entry["pose"])
                target["pose"] = copy.deepcopy(entry["pose"])
            if "opening_fraction" in entry:
                opening = float(entry["opening_fraction"])
                if not np.isfinite(opening) or not 0 <= opening <= 1:
                    raise ValueError("opening_fraction must lie in [0,1]")
                target["opening_fraction"] = opening
        return target

    def _encode(self, target):
        native_target = np.linalg.inv(self.episode_from_world) @ _pose_matrix(target["pose"]) @ np.linalg.inv(self.native_from_tcp)
        current = self._native_pose()
        delta = np.r_[native_target[:3, 3] - current[:3, 3],
                      Rotation.from_matrix(native_target[:3, :3] @ current[:3, :3].T).as_rotvec()]
        low, high = np.asarray(self.controller.output_min), np.asarray(self.controller.output_max)
        ilow, ihigh = np.asarray(self.controller.input_min), np.asarray(self.controller.input_max)
        if np.any(high <= low):
            raise ValueError("Invalid native OSC scaling")
        arm = np.clip(ilow + (delta - low) * (ihigh - ilow) / (high - low), ilow, ihigh)
        # PandaGripper slews a two-finger actuator target on each native action.
        drive_opening = (1.0 + float(np.asarray(self.gripper.current_action).ravel()[0])) / 2
        error = drive_opening - target["opening_fraction"]
        grip = 0.0 if abs(error) < self.gripper.speed / 4 + 1e-8 else float(np.sign(error))
        return np.r_[arm, grip]

    def _native_step(self, action, settling=False):
        action = np.asarray(action, dtype=float)
        before = float(self.env.sim.data.time)
        try:
            _obs, _reward, done, _info = self.env.step(action)
            duration = float(self.env.sim.data.time) - before
            self.native_actions += 1
            self.policy_actions += int(not settling)
            self.version += 1
            ticks = duration / float(self.env.sim.model.opt.timestep)
            if abs(ticks - round(ticks)) > 1e-5:
                raise RuntimeError("Native simulation time is not an integral physics substep count")
            count = int(round(ticks))
            self.physics_substeps += count
            self.native_trace.append({"action": action.tolist(), "settling": settling,
                                      "sim_time_s": float(self.env.sim.data.time) - self.origin_time,
                                      "state_sha256": _array_digest(self.env.get_sim_state())})
            budget_count = self.native_actions if self.budget_includes_settle else self.policy_actions
            if bool(done) and self.stop_on_success:
                self.terminal, self.terminal_reason = True, "native_terminal"
            if budget_count >= self.max_actions:
                self.terminal, self.terminal_reason = True, "native_action_budget"
        except Exception as error:
            self.fault = {"stage": "native_dispatch", "message": str(error)}
            raise RuntimeError("ambiguous_action: native action may have executed; do not replay") from error
        return duration, count

    def step(self, targets, request_id=None, expected_version=None):
        self._require_ready()
        request_id = uuid.uuid4().hex if request_id is None else request_id
        if not isinstance(request_id, str) or not request_id or Path(request_id).name != request_id or request_id in {".", ".."}:
            raise ValueError("invalid_targets: request_id must be a nonempty filename component")
        request = {"targets": targets, "expected_version": expected_version}
        signature = _digest(json.dumps(request, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
        if request_id in self.receipts:
            old_signature, receipt = self.receipts[request_id]
            if old_signature != signature:
                raise ValueError("Request ID reused with a different native command")
            return copy.deepcopy(receipt)
        if self.fault:
            raise RuntimeError("ambiguous_action: LIBERO backend is faulted; reconcile instead of replaying")
        if self.terminal or self.final_result is not None:
            raise RuntimeError("episode_terminated: no actions are accepted after native terminal/finalize")
        if expected_version is not None and int(expected_version) != self.version:
            raise ValueError("STALE_STATE: expected_version does not match native state")
        target = self._validate_targets(targets)
        action = self._encode(target)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("Invalid 7D native Panda OSC action")
        before = self.read_state()
        intent = self.artifacts / "receipts" / (request_id + ".intent.json")
        if intent.exists():
            self.fault = {"stage": "existing_intent", "request_id": request_id}
            raise RuntimeError("ambiguous_action: durable intent exists without a reconciled receipt")
        _json_write(intent, {"request_id": request_id, "request_sha256": signature,
                             "request": request, "accepted_target": target, "native_action": action.tolist(),
                             "before": before})
        try:
            duration, substeps = self._native_step(action)
            self.target = target
            receipt = {
                "request_id": request_id, "before": before, "after": self.read_state(),
                "native_actions": 1, "physics_substeps": substeps, "actual_duration_s": duration,
                "terminal": self.terminal, "stop_reason": self.terminal_reason,
            }
            _json_write(intent.with_name(request_id + ".receipt.json"),
                        {"request_sha256": signature, "native_action": action.tolist(), "receipt": receipt})
            self.receipts[request_id] = (signature, copy.deepcopy(receipt))
        except Exception as error:
            self.fault = {"stage": "native_dispatch_or_receipt", "request_id": request_id, "message": str(error)}
            raise RuntimeError("ambiguous_action: LIBERO dispatch or durable receipt failed; do not replay") from error
        return receipt

    def capture(self, camera_ids=None, *, _arrays=None):
        self._require_ready()
        # The optional sink belongs to this call only; no sensor arrays are cached on Backend.
        if _arrays is not None and _arrays:
            raise ValueError('Capture arrays require a fresh empty sink')
        names = self.cameras if camera_ids is None else list(camera_ids)
        if not names or len(set(names)) != len(names) or set(names) - set(self.cameras):
            raise ValueError("Select unique configured cameras")
        from PIL import Image
        from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix, get_real_depth_map
        self.snapshot_number += 1
        snapshot_id = f"{self.episode_id}-s{self.snapshot_number:06d}"
        directory = self.artifacts / "snapshots" / snapshot_id
        directory.mkdir(parents=True)
        time_before = float(self.env.sim.data.time)
        version_before, physics_before = self.version, self.physics_substeps
        frames, captured = {}, {}
        for name in names:
            rendered = self.env.sim.render(width=self.width, height=self.height,
                                           camera_name=name, depth=self.depth_enabled)
            if self.depth_enabled:
                rgb, raw_depth = rendered
                depth = np.ascontiguousarray(get_real_depth_map(self.env.sim, raw_depth)[::-1], dtype=np.float32)
                depth_path = directory / f"{name}.depth.npy"
                np.save(depth_path, depth, allow_pickle=False)
            else:
                rgb, depth_path, depth = rendered, None, None
            # MjSim.render returns OpenGL bottom-left arrays. Apply the same
            # vertical flip to both modalities, then use optical top-left K/T.
            rgb = np.ascontiguousarray(rgb[::-1], dtype=np.uint8)
            noise_lvl = int(getattr(self.env, "noise", 0) or 0)
            if noise_lvl != 0 and name == "agentview":
                ew = _module("envs.env_wrapper")
                pil_im = Image.fromarray(rgb)
                if noise_lvl <= 10:
                    rgb = np.asarray(ew.motion_blur(pil_im, severity=noise_lvl), dtype=np.uint8)
                elif noise_lvl <= 20:
                    rgb = np.asarray(ew.gaussian_blur(pil_im, severity=noise_lvl - 10), dtype=np.uint8)
                elif noise_lvl <= 30:
                    rgb = np.asarray(ew.zoom_blur(pil_im, severity=noise_lvl - 20), dtype=np.uint8)
                elif noise_lvl <= 40:
                    rgb = np.asarray(ew.fog(pil_im, severity=noise_lvl - 30), dtype=np.uint8)
                elif noise_lvl <= 50:
                    rgb = np.asarray(ew.glass_blur(pil_im, severity=noise_lvl - 40), dtype=np.uint8)
                rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
            rgb_path = directory / f"{name}.rgb.png"
            Image.fromarray(rgb).save(rgb_path)
            k = get_camera_intrinsic_matrix(self.env.sim, name, self.height, self.width)
            transform = self.episode_from_world @ get_camera_extrinsic_matrix(self.env.sim, name)
            frames[name] = {
                "rgb_path": str(rgb_path), "width": self.width, "height": self.height,
                "rgb_sha256": _digest(rgb_path.read_bytes()),
                "depth_path": str(depth_path) if depth_path is not None else None,
                "depth_type": "optical_z" if depth_path is not None else None,
                "K": np.asarray(k).tolist(), "T_episode_camera": transform.tolist(),
                "geometry_available": depth_path is not None,
                "image_origin": "top_left", "pixel_grid": "raw_capture",
                "display_transform": {"kind": "identity", "source_width": self.width, "source_height": self.height},
                "native_to_geometry_image": {"vertical_flip": True},
                "source": "official_MjSim.render_and_robosuite_camera_utils",
            }
            if _arrays is not None:
                # Detach from renderer buffers before another camera or robot-mask render can reuse them.
                captured[name] = (rgb.copy(), depth.copy() if depth is not None else None)
        if float(self.env.sim.data.time) != time_before:
            raise RuntimeError("Camera capture unexpectedly advanced simulation")
        if _arrays is not None:
            if self.version != version_before or self.physics_substeps != physics_before:
                raise RuntimeError('Camera capture changed the native state version or physics frame')
            _arrays.update(captured)
        return {"snapshot_id": snapshot_id, "episode_id": self.episode_id, "state_version": self.version,
                "physics_frame": self.physics_substeps,
                "sim_time_s": time_before - self.origin_time, "frames": frames}

    def finalize(self, reason="finish"):
        self._require_ready()
        if self.fault:
            raise RuntimeError("ambiguous_action: cannot finalize a faulted LIBERO action as a complete episode")
        if self.final_result is None:
            success = bool(self.env.check_success())
            self.final_result = {
                "success": success, "score": float(success),
                "terminal_reason": self.terminal_reason or reason,
                "counters": self.read_state()["counters"],
                "native_evaluator": "LIBERO.check_success", "init_identity": copy.deepcopy(self.init_identity),
            }
            self.terminal = True
            self.terminal_reason = self.final_result["terminal_reason"]
            (self.artifacts / "native-action-trace.json").write_text(json.dumps(self.native_trace, indent=2) + "\n")
        return copy.deepcopy(self.final_result)

    def _open_controller(self):
        """Bind the mature single-arm executor to the already reset official environment."""
        self._require_ready()
        sim = LiberoSimBinding(self)
        server = Server()
        server.sim = sim
        server.robot = PandaArm(sim, WorldDeltaOSCView(self.controller), self.gripper)
        server.start_tcp = sim.tcp()
        server.home_joints = sim.arm_joints()
        # Publish only a complete binding, as the former service constructor did.
        self.arm_sim, self.arm_server = sim, server
        self.operation_receipts = {}

    def _opened(self, arguments):
        backend = self
        task = f'{backend.suite_name}_t{backend.task_id}'
        if arguments.get('task', task) != task or int(arguments.get('seed', backend.init_identity['seed'])) != backend.init_identity['seed']:
            raise Refused('Requested task/seed differs from the explicit native initialization')
        site_to_tool = np.eye(4)
        site_to_tool[:3, :3] = A.PANDA_SITE_TO_TOOL
        facts = {'task': task, 'suite': backend.suite_name, 'task_index': backend.task_id,
                 'seed': backend.init_identity['seed'], 'init_state': backend.init_identity['init_index'],
                 'instruction': backend.instruction, 'robot': 'Panda', 'horizon': backend.max_actions,
                 'step_s': backend.control_dt, 'settle_steps': backend.init_identity['actual_settle_steps'],
                 'init_identity': backend.init_identity,
                 'binding': {'tool_axes': '+X approach,+Y closing,+Z cross',
                             'frame': 'native robot0_base at reset',
                             'frame_id': backend.episode_id + ':robot0_base',
                             'T_arm_native_episode': (self.arm_sim.to_start @ np.linalg.inv(backend.episode_from_world)).tolist(),
                             'T_tool_canonical': (np.linalg.inv(site_to_tool) @ backend.native_from_tcp).tolist()}}
        return {'facts': facts, 'start': self.arm_sim.proprio(), 'level': self.arm_server.robot.level()}


    def arm_call(self, operation, arguments=None, request_id=None, expected_version=None):
        if not hasattr(self, 'arm_server'):
            self._open_controller()
        backend, arguments = self, arguments or {}
        if operation not in self.MUTATIONS | self.READS:
            raise ValueError('Unsupported Hexa LIBERO operation')
        request_id = request_id or 'hexa-' + uuid.uuid4().hex
        if not isinstance(request_id, str) or Path(request_id).name != request_id or request_id in ('', '.', '..'):
            raise ValueError('Invalid Hexa request identity')
        request = {'operation': operation, 'arguments': arguments, 'expected_version': expected_version}
        fingerprint = hashlib.sha256(json.dumps(_json(request), sort_keys=True, allow_nan=False).encode()).hexdigest()
        if request_id in self.operation_receipts:
            old_hash, reply = self.operation_receipts[request_id]
            if old_hash != fingerprint:
                raise ValueError('Hexa request ID reused with changed arguments')
            return copy.deepcopy(reply)
        if backend.fault:
            raise RuntimeError('ambiguous_action: native LIBERO is faulted; do not replay')
        if expected_version is not None and int(expected_version) != backend.version:
            raise ValueError('stale_state: Hexa expected version differs from native state')
        moving = operation in self.MUTATIONS
        if moving and self.arm_sim.over:
            raise ValueError('episode_terminated: native LIBERO has ended')
        before = backend.read_state()
        intent = backend.artifacts / 'hexa-receipts' / (request_id + '.intent.json')
        if moving:
            if intent.exists():
                backend.fault = {'request_id': request_id, 'stage': 'unresolved_hexa_intent'}
                raise RuntimeError('ambiguous_action: unresolved Hexa intent; do not replay')
            _json_write(intent, {'request': request, 'request_sha256': fingerprint, 'before': before})
        try:
            try:
                result = self._opened(arguments) if operation == 'open' else self.arm_server.handle(operation, arguments)
                reply = {'ok': True, **result}
            except Refused as error:
                if backend.version != before['state_version']:
                    raise RuntimeError('Hexa refusal occurred after native motion') from error
                reply = {'ok': False, 'kind': 'refused', 'error': str(error)}
            after = backend.read_state()
            events = [('observation', item) for item in self.arm_sim.observations]
            self.arm_sim.observations.clear()
            if moving:
                receipt = {'request_id': request_id, 'before': before, 'after': after,
                           'native_actions': after['counters']['native_actions'] - before['counters']['native_actions'],
                           'physics_substeps': after['counters']['physics_substeps'] - before['counters']['physics_substeps'],
                           'actual_duration_s': after['sim_time_s'] - before['sim_time_s'],
                           'terminal': after['terminal'], 'execution_state': 'known',
                           'stop_reason': backend.terminal_reason}
                events.append(('action', {'method': operation, 'request_id': request_id,
                                          'arguments': arguments, 'receipt': receipt}))
            reply = _json({**reply, 'status': self.arm_sim.status(), 'native_state_version': backend.version,
                           'public_state': after, 'public_snapshot': self.arm_sim.latest_snapshot,
                           'public_events': events})
            if moving:
                _json_write(intent.with_name(request_id + '.receipt.json'), {'request_sha256': fingerprint, 'reply': reply})
            self.operation_receipts[request_id] = (fingerprint, copy.deepcopy(reply))
            return reply
        except BaseException as error:
            if moving:
                backend.fault = {'request_id': request_id, 'stage': 'hexa_operation', 'message': str(error)}
                raise RuntimeError('ambiguous_action: Hexa native operation may have executed; do not replay') from error
            raise

    def close(self):
        if not self.closed:
            self.closed = True
            if self.env is not None:
                self.env.close()
