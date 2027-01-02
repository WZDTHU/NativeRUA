"""Official RoboDojo adapter. Native imports and physics stay in this process.

X5 pad calibration and rendered camera-projection conventions are informed by
Uni-Robot-Agent (MIT); provenance and its notice are in docs/NATIVERUA_SOURCES.md.
"""
from __future__ import annotations

import copy
import faulthandler
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import sysconfig
import tempfile
import time
import traceback
import uuid
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


# Columns are canonical X(closing), Y, Z(approach), expressed in native link6.
T_LINK_TCP = np.array([[0., 0., 1., .149335],
                      [1., 0., 0., -.000002],
                      [0., 1., 0., -.000854],
                      [0., 0., 0., 1.]])
X5_URDF_SHA256 = "a31a0d3a957196ea42d216036db2fffdf7678f4f36f65f90a0b69c58daa8d7d0"
CAMERA_ALIASES = {"head": ("cam_head", "cam_high"),
                  "left_wrist": ("cam_left_wrist", "cam_wrist"),
                  "right_wrist": ("cam_right_wrist",)}
REQUEST_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}\Z")


def validate_x5_urdf(content):
    raw = hashlib.sha256(content).hexdigest()
    normalized = hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest()
    if normalized != X5_URDF_SHA256:
        raise ValueError(f"calibration_mismatch: X5 URDF raw SHA256 {raw}, LF SHA256 {normalized}; "
                         f"expected LF SHA256 {X5_URDF_SHA256}")
    return raw, normalized


def _nearest_equivalent_joints(solution, current, limits):
    """Choose legal 2*pi representations; never change an IK branch or clip angles."""
    solution, current, limits = (np.asarray(value, dtype=float) for value in
                                 (solution, current, limits))
    if (solution.ndim != 1 or not len(solution) or current.shape != solution.shape
            or limits.shape != (len(solution), 2)
            or not all(np.isfinite(value).all() for value in (solution, current, limits))
            or np.any(limits[:, 0] > limits[:, 1])):
        raise ValueError("invalid_ik: finite matching joint vectors and ordered limits required")
    selected, turns = [], []
    for angle, now, (low, high) in zip(solution, current, limits):
        first = math.ceil((low-angle)/(2*math.pi))
        last = math.floor((high-angle)/(2*math.pi))
        if first > last:
            raise ValueError("invalid_ik: no whole-turn equivalent lies inside robot joint limits")
        turn = min(last, max(first, round((now-angle)/(2*math.pi))))
        selected.append(angle + turn*2*math.pi)
        turns.append(turn)
    return np.asarray(selected), turns


def _urdf_arm_chain(content, joint_names, base, tip):
    """Read the calibrated robot-only FK chain in the native arm joint order."""
    edges = {joint.find("child").get("link"): joint
             for joint in ET.fromstring(content).findall("joint")}
    chain, visited = [], set()
    while tip != base:
        if tip in visited or tip not in edges:
            raise ValueError("invalid_kinematics: missing or cyclic native arm chain")
        visited.add(tip)
        joint = edges[tip]
        kind, name = joint.get("type"), joint.get("name")
        if kind not in {"fixed", "revolute", "continuous"}:
            raise ValueError("invalid_kinematics: whole-turn equivalence requires revolute joints")
        origin = joint.find("origin")
        xyz = np.fromstring(origin.get("xyz", "0 0 0") if origin is not None else "0 0 0", sep=" ")
        rpy = np.fromstring(origin.get("rpy", "0 0 0") if origin is not None else "0 0 0", sep=" ")
        axis = joint.find("axis")
        axis = np.fromstring(axis.get("xyz", "1 0 0") if axis is not None else "1 0 0", sep=" ")
        if (any(value.shape != (3,) or not np.isfinite(value).all() for value in (xyz, rpy, axis))
                or (kind != "fixed" and np.linalg.norm(axis) < 1e-12)):
            raise ValueError("invalid_kinematics: invalid native arm origin or axis")
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
        transform[:3, 3] = xyz
        chain.insert(0, (None if kind == "fixed" else name, transform,
                         axis/np.linalg.norm(axis) if kind != "fixed" else axis))
        tip = joint.find("parent").get("link")
    moving = [name for name, _, _ in chain if name is not None]
    if len(moving) != len(joint_names) or set(moving) != set(joint_names):
        raise ValueError("invalid_kinematics: URDF chain and native arm joint names differ")
    return chain


def _arm_fk(chain, joint_names, joints):
    values, result = dict(zip(joint_names, joints)), np.eye(4)
    for name, origin, axis in chain:
        motion = np.eye(4)
        if name is not None:
            motion[:3, :3] = Rotation.from_rotvec(axis*values[name]).as_matrix()
        result = result @ origin @ motion
    return result


def matrix(pose):
    if not isinstance(pose, dict) or set(pose) != {"position_m", "quaternion_wxyz"}:
        raise ValueError("invalid_pose: expected position_m and quaternion_wxyz")
    p = np.asarray(pose["position_m"], dtype=float)
    q = np.asarray(pose["quaternion_wxyz"], dtype=float)
    if p.shape != (3,) or q.shape != (4,) or not np.isfinite(np.r_[p, q]).all():
        raise ValueError("invalid_pose: expected finite position[3] and wxyz[4]")
    if not np.isclose(np.linalg.norm(q), 1., atol=1e-5):
        raise ValueError("invalid_pose: quaternion must have unit norm")
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
    t[:3, 3] = p
    return t


def pose(t):
    q = Rotation.from_matrix(np.asarray(t)[:3, :3]).as_quat()
    return {"position_m": np.asarray(t)[:3, 3].tolist(),
            "quaternion_wxyz": q[[3, 0, 1, 2]].tolist()}


def native_to_tcp(native_pose):
    return pose(matrix({"position_m": native_pose[:3],
                        "quaternion_wxyz": native_pose[3:]}) @ T_LINK_TCP)


def tcp_to_native(tcp_pose):
    value = pose(matrix(tcp_pose) @ np.linalg.inv(T_LINK_TCP))
    return value["position_m"] + value["quaternion_wxyz"]


def projection_intrinsic(params, image_shape):
    """Actual rendered USD row-vector projection -> integer pixel-centre K."""
    if params.get("cameraModel") != "pinhole":
        raise ValueError("calibration_unavailable: camera is not pinhole")
    projection = np.asarray(params.get("cameraProjection", []), dtype=float)
    if projection.size != 16 or not np.isfinite(projection).all():
        raise ValueError("calibration_unavailable: missing render projection")
    p = projection.reshape(4, 4)
    zeros = p[[0, 0, 0, 1, 1, 1, 3, 3, 3], [1, 2, 3, 0, 2, 3, 0, 1, 3]]
    if not np.allclose(zeros, 0, atol=1e-9) or not np.isclose(p[2, 3], -1):
        raise ValueError("calibration_unavailable: unsupported projection convention")
    height, width = image_shape[:2]
    if tuple(params.get("renderProductResolution", ())) != (width, height):
        raise ValueError("calibration_unavailable: projection and image grids differ")
    if min(p[0, 0], p[1, 1]) <= 0:
        raise ValueError("calibration_unavailable: invalid focal length")
    return np.array([[width * p[0, 0] / 2, 0., width * (1-p[2, 0]) / 2-.5],
                     [0., height * p[1, 1] / 2, height * (1+p[2, 1]) / 2-.5],
                     [0., 0., 1.]])


def _json_write(path, value):
    strict = os.environ.get("NATIVERUA_STRICT_FSYNC") == "1"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as handle:
        json.dump(value, handle, indent=2)
        handle.flush()
        if strict:
            os.fsync(handle.fileno())
    os.replace(tmp, path)
    if strict:
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _mount_type(path):
    """Record placement evidence; never infer cache performance from its path."""
    matches = []
    resolved = str(Path(path).resolve())
    try:
        for row in Path("/proc/self/mountinfo").read_text().splitlines():
            left, right = row.split(" - ", 1)
            mount = left.split()[4].replace("\\040", " ")
            if resolved == mount or resolved.startswith(mount.rstrip("/")+"/"):
                matches.append((len(mount), right.split()[0]))
    except (OSError, ValueError, IndexError):
        return None
    return max(matches)[1] if matches else None


class _ResetCallback:
    """The native evaluator requests a policy reset; the actor lives in host."""
    def __init__(self, **kwargs):
        pass

    def call(self, func_name, **kwargs):
        if func_name != "reset":
            raise RuntimeError("Native evaluator cannot call an external actor")

    def close(self):
        pass


class Backend:
    # SimulationApp.close can exit Python before a final RPC; acceptance is not exit.
    shutdown_exits_process = True

    def __init__(self, spec, artifacts):
        self.spec = copy.deepcopy(spec)
        self.options = spec.get("backend", {})
        self.protocol = spec.get("protocol", {})
        if self.protocol.get("native_success_termination", True) is not True:
            raise ValueError("unsupported_profile: native automatic success termination is retained")
        period = float(self.protocol.get("snapshot_period_s", 0.))
        if not math.isfinite(period) or period < 0:
            raise ValueError("invalid_protocol: snapshot_period_s must be finite and nonnegative")
        if int(self.protocol.get("max_intermediate_frames", 16)) < 0:
            raise ValueError("invalid_protocol: max_intermediate_frames must be nonnegative")
        task = spec["task"]
        self.task = task if isinstance(task, str) else task["name"]
        self.artifacts = Path(artifacts).resolve()
        self.artifacts.mkdir(parents=True, exist_ok=True)
        raw_source = self.options.get("source") or os.environ.get("ROBODOJO_ROOT", "/path/to/RoboDojo")
        self.root = Path(raw_source).resolve()
        self.episode_id = spec.get("episode_id", "robodojo-" + uuid.uuid4().hex[:12])
        self.started = self.closed = self.sealed = False
        self.physics_steps = self.native_actions = self.snapshot_count = 0
        self.result = None
        self.fault = None
        self.targets, self.joint_targets = {}, {}
        self.receipts = {}
        self.capture_cache = {}
        self.capture_stats = {"native_capture_calls": 0, "cache_hits": 0, "wall_time_s": 0.}
        self.geometry_readers = {}
        self.active_request = None
        self.intermediate_snapshots = []
        self.dropped_samples = 0
        self.last_sample_frame = 0
        self.depth_enabled = bool(self.options.get("depth", False))
        self.calibration_enabled = bool(self.options.get("calibration", self.depth_enabled))
        if self.depth_enabled and not self.calibration_enabled:
            raise ValueError("invalid_profile: depth requires calibration")
        interval = float(self.options.get("startup_trace_interval_s", 0.))
        if not math.isfinite(interval) or interval < 0:
            raise ValueError("invalid_profile: startup_trace_interval_s must be finite and nonnegative")
        trace = (self.artifacts / "startup-python-stacks.log").open("ab", buffering=0)
        if interval:
            faulthandler.dump_traceback_later(interval, repeat=True, file=trace)
        try:
            self._boot_stage("boot_entered")
            self._boot()
            self._boot_stage("boot_ready")
        except BaseException as error:
            # Kit's shutdown_and_release_framework can terminate the process
            # with exit 0. Calling app.close here would hide the original
            # exception before our caller can persist its failure report.
            # This backend is process-isolated; let the failed process exit
            # after the exception/report has reached the parent.
            failure = {"type": type(error).__name__, "message": str(error),
                       "traceback": traceback.format_exc(), "pid": os.getpid(),
                       "last_boot_phase": json.loads((self.artifacts / "boot-status.json").read_text())}
            _json_write(self.artifacts / "boot-error.json", failure)
            self._boot_stage("boot_failed", error_type=type(error).__name__, error_message=str(error))
            sys.stderr.write(failure["traceback"])
            sys.stderr.flush()
            raise
        finally:
            if interval:
                faulthandler.cancel_dump_traceback_later()
            trace.close()

    def _boot_stage(self, phase, **details):
        record = {"phase": phase, "unix": time.time(), "monotonic": time.monotonic(),
                  "pid": os.getpid(), "physics_substeps": self.physics_steps,
                  "native_actions": self.native_actions, **details}
        with (self.artifacts / "boot-phases.jsonl").open("a") as stream:
            stream.write(json.dumps(record)+"\n")
            stream.flush()
            os.fsync(stream.fileno())
        _json_write(self.artifacts / "boot-status.json", record)

    def _boot(self):
        if not (self.root / "src/eval_client/eval_env.py").is_file():
            raise ValueError("invalid_source: official RoboDojo source is missing")
        scripts = sysconfig.get_path("scripts")
        if os.environ.get("PATH", "").split(os.pathsep)[0] != scripts:
            os.environ["PATH"] = scripts + os.pathsep + os.environ.get("PATH", "")
        os.environ["ROBODOJO_RUN_ID"] = self.episode_id
        os.environ["ROBODOJO_ARTIFACT_ROOT"] = str(self.artifacts)
        expected_uuid = self.options["gpu_uuid"]
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if visible and expected_uuid not in visible.split(","):
            raise ValueError("gpu_not_leased: requested UUID is outside inherited CUDA GPU lease")
        os.environ["CUDA_VISIBLE_DEVICES"] = expected_uuid
        from nativerua.adapters.robodojo.graphics import configure
        driver_environment = os.environ.copy()
        if self.options.get("library_dirs"):
            driver_environment["LD_LIBRARY_PATH"] = os.pathsep.join([
                *self.options["library_dirs"], driver_environment.get("LD_LIBRARY_PATH", "")])
        graphics_proof = configure(driver_environment, expected_uuid)
        os.environ.update({key: driver_environment[key] for key in
                           ("VK_DRIVER_FILES", "VK_ICD_FILENAMES", "NATIVERUA_RENDERER_GPU_INDEX")})
        graphics = graphics_proof["renderer_index"]
        self.graphics_index = graphics
        _json_write(self.artifacts / "graphics-admission.json", graphics_proof)
        self._boot_stage("graphics_admitted", physical_gpu_uuid=expected_uuid, graphics_kit_index=graphics)
        sys.path[:0] = [str(self.root), str(self.root / "XPolicyLab")]
        os.chdir(self.artifacts)
        import yaml
        task_config = yaml.safe_load((self.root / "task/RoboDojo/config" / (self.task + ".yml")).read_text())
        monitor_enabled = bool(task_config.get("Articulation"))
        if monitor_enabled:
            from src.eval_client.physx_warning_monitor import get_monitor
            get_monitor().start(enabled=True)
        # App must precede every simulator-dependent native module import.
        from isaaclab.app import AppLauncher
        from env.camera_manager.capture.render_sync import zero_delay_kit_args
        cache_base = self.options.get("cache_root") or os.environ.get("NX_JOB_SCRATCH") or "/tmp"
        cache_base = Path(cache_base).resolve()
        cache_base.mkdir(parents=True, exist_ok=True)
        kit = Path(tempfile.mkdtemp(prefix="nativerua-kit-", dir=cache_base))
        self.kit_cache = kit
        package = Path(sysconfig.get_path("purelib")) / "isaacsim"
        extensions = [package / name for name in ("exts", "extscache", "apps")]
        if not all(path.is_dir() for path in extensions):
            raise ValueError("invalid_environment: complete installed IsaacSim extension folders required")
        if any(any(char.isspace() for char in str(path)) for path in [kit, *extensions]):
            raise ValueError("invalid_environment: Kit arguments require paths without whitespace")
        for name in ("registry", "data", "logs", "documents/app", "documents/shared", "cache"):
            (kit / name).mkdir(parents=True, exist_ok=True)
        derived_cache = Path(
            self.options.get("derived_cache_root")
            or os.environ.get("NATIVERUA_DERIVED_CACHE_ROOT")
            or (cache_base / "nativerua-derived-data-cache")
        ).resolve()
        derived_cache.mkdir(parents=True, exist_ok=True)
        cache_record = {"configured_cache_root": self.options.get("cache_root"),
                        "cache_root": str(kit), "derived_cache_root": str(derived_cache),
                        "filesystem_type": _mount_type(kit),
                        "artifacts": str(self.artifacts), "artifacts_filesystem_type": _mount_type(self.artifacts),
                        "kit_log_path": str(self.artifacts / "kit.log"),
                        "placement_is_not_a_root_cause_claim": True}
        _json_write(self.artifacts / "cache-placement.json", cache_record)
        kit_args = zero_delay_kit_args() + " " + " ".join([
            *("--ext-folder=" + str(path) for path in extensions),
            "--portable-root", str(kit),
            f"--/app/extensions/registryCache={kit / 'registry'}",
            f"--/app/userConfigPath={kit / 'data/user.config.json'}",
            "--/app/settings/loadUserConfig=false", "--/app/settings/persistent=false",
            f"--/app/tokens/app_documents={kit / 'documents/app'}",
            f"--/app/tokens/shared_documents={kit / 'documents/shared'}",
            f"--/app/tokens/omni_documents={kit / 'documents'}",
            f"--/app/tokens/cache={kit / 'cache'}", f"--/app/tokens/data={kit / 'data'}",
            f"--/app/tokens/omni_cache={kit / 'cache'}",
            f"--/app/tokens/omni_global_cache={kit / 'cache/global'}",
            f"--/UJITSO/datastore/localCachePath={derived_cache}",
            f"--/log/file={self.artifacts / 'kit.log'}",
            f"--/renderer/activeGpu={graphics}",
            "--/renderer/multiGpu/enabled=false", "--/renderer/multiGpu/autoEnable=false",
        ])

        class DeviceLauncher(AppLauncher):
            # Official 5.1 AppLauncher overwrites active_gpu with CUDA ordinal.
            # Vulkan enumerates physical graphics devices; CUDA can be UUID-masked.
            def _resolve_device_settings(self, args):
                super()._resolve_device_settings(args)
                args.update(active_gpu=graphics, physics_gpu=0, multi_gpu=False)

        self._boot_stage("app_launcher_enter", cache=cache_record, kit_args=kit_args, argv=sys.argv)
        launcher = DeviceLauncher(headless=True, enable_cameras=True, device="cuda:0",
                                  active_gpu=graphics, physics_gpu=0, multi_gpu=False,
                                  kit_args=kit_args)
        self.app = launcher.app
        self._boot_stage("app_launcher_returned")
        launcher_source = Path(sys.modules[AppLauncher.__module__].__file__)
        _json_write(self.artifacts / "native-launch.json", {
            "graphics_kit_index": graphics, "physical_gpu_uuid": expected_uuid,
            "physics_cuda_ordinal": 0,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "environment_scripts": scripts,
            "multi_gpu": False, "app_launcher_source": str(launcher_source),
            "app_launcher_sha256": hashlib.sha256(launcher_source.read_bytes()).hexdigest(),
            "official_issue": "https://github.com/isaac-sim/IsaacLab/issues/2756"})
        from omegaconf import OmegaConf
        from src.eval_client import eval_env
        from utils.pipeline_utils import process_config, process_randomization

        def load(path):
            return yaml.safe_load(Path(path).read_text())

        config_root = self.root / "env_cfg"
        evaluation = load(config_root / "arx_x5.yml")
        evaluation.update(task_name=self.task, num_envs=1, device_id=0,
                          eval_batch=False, policy_name="nativerua", seed=int(self.spec["init"].get("layout_group", 0)),
                          eval_num=1, additional_info=self.episode_id,
                          physx_monitor_enabled=monitor_enabled)
        cfg = {name: load(config_root / name / (evaluation["config"][name] + ".yml"))
               for name in ("sim", "scene", "robot", "camera")}
        cfg.update(task_env=task_config,
                   eval_cfg=evaluation, deploy_cfg={"port": 1, "host": "127.0.0.1"})
        cfg = OmegaConf.create(cfg)
        cfg, _ = process_config(process_randomization(cfg), task_name=self.task)
        cfg.sim.scene.num_envs = 1
        cfg.sim.seed = [0]
        # The official runner adds this after task-specific process_config;
        # CameraManager.create_cameras consumes it for every render product.
        OmegaConf.update(cfg, "camera.default_frequency",
                         evaluation["observation"].get("collect_freq", 0), force_add=True)
        _json_write(self.artifacts / "native-env-config.json", OmegaConf.to_container(cfg, resolve=True))
        original_client = eval_env.WsModelClient
        eval_env.WsModelClient = _ResetCallback
        try:
            self._boot_stage("native_environment_enter")
            self.env = eval_env.create_eval_env(cfg, self.app)
            self._boot_stage("native_environment_returned")
        finally:
            eval_env.WsModelClient = original_client
        self.env.save_dir = str(self.artifacts / "official")
        self.env._stream_dir = str(Path(self.env.save_dir) / "_stream")
        self.env.obs_manager.obs_config["save_dir"] = self.env.save_dir
        # Preserve the official runner's simulation device/fabric defaults.
        # AppLauncher rendering and cuRobo IK have separate GPU bindings.
        _json_write(self.artifacts / "native-simulation-profile.json", {
            "configured_device": cfg.sim.get("device", None),
            "effective_device": str(self.env.device), "use_fabric": bool(self.env.use_fabric),
            "profile": "official_main_without_sim_device_override",
            "source_sha256": {path: hashlib.sha256((self.root/path).read_bytes()).hexdigest()
                              for path in ["src/eval_client/main.py", "env/environment/base_env.py",
                                           "env_cfg/sim/sim_config.yml"]}})
        self.dt = float(self.env.dt)
        self.control_dt_s = float(self.env.obs_manager.collect_interval) * self.dt
        self._boot_stage("native_timing_bound", dt_s=self.dt, control_dt_s=self.control_dt_s)
        self.robots = {r.arm_name.removesuffix("_arm"): r
                       for r in self.env.robot_manager.robot_list if r.type == "target"}
        _json_write(self.artifacts / "native-robot-assets.json", [
            {"arm_name": r.arm_name, "ownership": r.type, "robot_name": r.robot_name,
             "ee_link_name": r.ee_link_name, "urdf_path": r.urdf_path}
            for r in self.env.robot_manager.robot_list])
        if not self.robots or any(r.robot_name != "x5" or r.ee_link_name != "link6"
                                  for r in self.robots.values()):
            raise ValueError("unsupported_robot: V1 RoboDojo binding requires target X5 link6")
        self.robot_hashes = {}
        self.robot_normalized_hashes = {}
        self.arm_chains = {}
        for name, robot in self.robots.items():
            content = Path(robot.urdf_path).read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            self._boot_stage("native_robot_asset_read", arm_id=name, urdf_path=robot.urdf_path,
                             urdf_sha256=digest,
                             urdf_lf_sha256=hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest())
            raw, normalized = validate_x5_urdf(content)
            self.robot_hashes[name] = raw
            self.robot_normalized_hashes[name] = normalized
            self.arm_chains[name] = _urdf_arm_chain(
                content, robot.arm_joints_name, robot.base_link, robot.ee_link_name)
        native_step = self.env.sim_step

        def counted_step(*args, **kwargs):
            result = native_step(*args, **kwargs)
            self._after_physics_step()
            return result

        self.env.sim_step = counted_step

    def _after_physics_step(self):
        self._sync_physics_frame()
        if not self.started or self.active_request is None:
            return
        period = float(self.protocol.get("snapshot_period_s", 0.))
        interval = max(1, math.ceil(period / self.dt))
        if period > 0 and self.physics_steps-self.last_sample_frame >= interval:
            maximum = int(self.protocol.get("max_intermediate_frames", 16))
            if len(self.intermediate_snapshots) < maximum:
                self.intermediate_snapshots.append(self.capture(self.protocol.get("sample_camera_ids")))
            else:
                self.dropped_samples += 1
            self.last_sample_frame = self.physics_steps

    def _sync_physics_frame(self):
        # SceneManager also steps IsaacRLEnv directly while loading/settling
        # layouts. Its native counter includes those calls and decimation;
        # counting only EvalEnv.sim_step callbacks would omit real physics.
        simulator = getattr(self.env, "sim", None)
        if simulator is not None:
            frame = int(simulator.unwrapped._sim_step_counter)
            if frame < self.physics_steps:
                raise RuntimeError("native_clock_reset: physics counter moved backwards")
            self.physics_steps = frame

    def describe(self):
        arms = [{"arm_id": name, "ownership": "policy", "robot": "X5",
                 "joint_names": list(r.arm_joints_name), "tcp_frame": "canonical_pad_center"}
                for name, r in self.robots.items()]
        arms += [{"arm_id": r.arm_name, "ownership": "environment", "robot": r.robot_name}
                 for r in self.env.robot_manager.robot_list if r.type != "target"]
        cameras = self._camera_map() if self.started else dict(CAMERA_ALIASES)
        capabilities = ["arm.pose", "gripper.scalar", "observations.temporal"]
        if len(self.robots) > 1:
            capabilities.append("arms.synchronous")
        if self.depth_enabled:
            capabilities.append("sensor.depth")
        if self.calibration_enabled:
            capabilities.append("camera.calibrated")
        camera_rows = []
        for alias, actual in cameras.items():
            width = height = None
            if self.started:
                names = list(self.env.camera_manager.camera_names[0])
                camera = self.env.camera_manager.cameras[0][names.index(actual)]
                width, height = map(int, camera.get_resolution())
            camera_rows.append({"camera_id": alias, "width": width, "height": height,
                                "has_depth": self.depth_enabled,
                                "has_calibration": self.calibration_enabled})
        return {"benchmark": "robodojo", "control_dt_s": self.control_dt_s,
                "arms": arms, "cameras": camera_rows, "capabilities": capabilities,
                "native_action_budget": int(self.env.step_lim),
                "binding": {"source": str(self.root), "controller": "native_curobo_joint_targets",
                            "T_native_tcp": T_LINK_TCP.tolist(), "asset_sha256": self.robot_hashes,
                            "asset_lf_sha256": self.robot_normalized_hashes,
                            "frame": "episode_origin", "quaternion": "wxyz",
                            "graphics_kit_index": self.graphics_index,
                            "physical_gpu_uuid": self.options["gpu_uuid"],
                            "launcher_physics_cuda_ordinal": 0,
                            "simulation_device": str(self.env.device),
                            "simulation_use_fabric": bool(self.env.use_fabric)}}

    def reset(self, init_ref=None):
        if self.started:
            raise ValueError("already_reset: launch a new native session for a new episode")
        init_ref = copy.deepcopy(init_ref or self.spec["init"])
        self.last_init_ref = copy.deepcopy(init_ref)
        path = Path(init_ref["layout_path"]).resolve()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != init_ref["sha256"]:
            raise ValueError("init_mismatch: layout SHA256 differs")
        layout = json.loads(path.read_text())
        group = int(init_ref.get("layout_group", 0))
        layout_id = int(init_ref.get("layout_id", 0))
        # Native SeedManager loads this exact file; RNG and layout identity are separate.
        self.env.seed_manager.seed_info = {layout_id: {"scene_layout": str(path)}}
        self.env.eval_seed = group
        self.env.reset(seed=[layout_id])
        self._sync_physics_frame()
        loaded = self.env.scene_manager.layout_manager.saved_layouts[0]
        if loaded != layout:
            raise RuntimeError("init_mismatch: native LayoutManager loaded different content")
        self.env.run_reward()
        if hasattr(self.env, "get_score"):
            self.env.get_score()
        if getattr(self.env, "interact", False) and hasattr(self.env, "query_support_arm_traj"):
            self.env.query_support_arm_traj(env_idx=0)
        self.started = True
        self.native_actions = int(self.env.take_action_cnt[0])
        self._rua_recorder = None
        self._rua_saved = False
        if (self.options.get("rua_realtime") or self.options.get("rua_record", False)
                or os.environ.get("NATIVERUA_RUA_RECORD") == "1"):
            if 0 in getattr(self.env, "unstable_envs", set()):
                raise RuntimeError("unstable_layout: native evaluator marked layout unstable at reset")
            import importlib.util
            rec_path = self.options.get("rua_recorder_path") or os.environ.get("RUA_RECORDER_PATH")
            if not rec_path:
                raise ValueError("Set backend.rua_recorder_path or RUA_RECORDER_PATH for rua_record or rua_realtime")
            spec_r = importlib.util.spec_from_file_location("_rua_recorder_mod", rec_path)
            mod_r = importlib.util.module_from_spec(spec_r)
            spec_r.loader.exec_module(mod_r)
            self._rua_recorder = mod_r.Recorder(self.env, str(self.root / "Assets"))
            if self.options.get("rua_realtime"):
                rt_path = self.options.get("rua_realtime_path") or os.environ.get("RUA_REALTIME_PATH")
                if not rt_path:
                    raise ValueError("Set backend.rua_realtime_path or RUA_REALTIME_PATH when rua_realtime=True")
                spec_rt = importlib.util.spec_from_file_location("_rua_realtime_mod", rt_path)
                mod_rt = importlib.util.module_from_spec(spec_rt)
                spec_rt.loader.exec_module(mod_rt)
                self._rua_realtime = mod_rt.Realtime(self.env, self._rua_recorder)
            else:
                self._rua_realtime = None
        manager = self.env.robot_manager
        self.gripper_limits = {}
        for name, robot in self.robots.items():
            key = manager.robot_key[manager.robot_list.index(robot)]
            limits = key.data.joint_pos_limits[0, robot.gripper_joint_indices[0]].cpu().numpy()
            if not np.isfinite(limits).all() or limits[1] <= limits[0]:
                raise ValueError("invalid_robot_state: physical gripper limits")
            self.gripper_limits[name] = limits
            self.joint_targets[name] = np.asarray(manager.get_joint(robot)[0], dtype=float).tolist()
        state = self.read_state()
        self.targets = {name: {"arm_id": name, "pose": value["pose"],
                               "opening_fraction": value["opening_fraction"]}
                        for name, value in state["arms"].items()}
        self.last_sample_frame = self.physics_steps
        identity = {"layout_path": str(path), "layout_sha256": digest,
                    "layout_id": layout_id, "layout_group": group,
                    "native_rng_seed": int(self.env.get_env_seed(0)),
                    "loaded_layout_path": str(self.env.seed_manager.seed_info[layout_id]["scene_layout"]),
                    "task": self.task, "settle_physics_substeps": self.physics_steps,
                    "settle_sim_time_s": self.physics_steps * self.dt,
                    "physics_clock_source": "official_DirectRLEnv._sim_step_counter",
                    "layout_document_type": type(layout).__name__}
        _json_write(self.artifacts / "init_identity.json", identity)
        instruction = self.env.obs_manager.instruction[0]
        detailed_list = getattr(self.env.obs_manager, "detailed_instruction", None)
        detailed_instruction = (
            detailed_list[0]
            if isinstance(detailed_list, (list, tuple)) and detailed_list and detailed_list[0]
            else None
        )
        return {"state": state, "init_identity": identity,
                "descriptor": self.describe(), "instruction": instruction,
                "detailed_instruction": detailed_instruction}

    def read_state(self):
        if not self.started:
            raise ValueError("not_reset: native episode has not been initialized")
        self._sync_physics_frame()
        manager = self.env.robot_manager
        arms = {}
        for name, robot in self.robots.items():
            native = np.asarray(manager.get_real_endpose(robot, is_relative=True)[0], dtype=float)
            joints = np.asarray(manager.get_joint(robot)[0], dtype=float)
            measured = float(manager.get_end_effector_real_val(robot)[0][0])
            low, high = self.gripper_limits[name]
            fraction = (measured-low)/(high-low)
            if robot.gripper_move["sign"] != 1:
                fraction = 1-fraction
            if not np.isfinite(np.r_[native, joints, measured]).all():
                raise RuntimeError("infrastructure_failure: nonfinite native robot state")
            applied = None
            control = getattr(manager, "control_manager", None)
            previous = getattr(control, "prev_control", None)
            entry = previous[0].get(manager.process_name(robot.gripper_name)) if previous else None
            if entry is not None:
                # Match official ObsManager's public ee_joint_state conversion.
                # prev_control is rate-limited around actual finger position;
                # self.targets is only the requested command, not this value.
                scale = np.asarray(robot.gripper_scale, dtype=float)
                position = np.asarray(entry["position"], dtype=float)
                if (scale.shape != (2,) or position.ndim != 1 or not len(position)
                        or not np.isfinite(np.r_[scale, position]).all() or scale[1] <= scale[0]):
                    raise RuntimeError("infrastructure_failure: invalid applied native gripper command")
                applied = ((float(position[0])-scale[0])/(scale[1]-scale[0])
                           if robot.gripper_move["sign"] == 1 else
                           (scale[1]-float(position[0]))/(scale[1]-scale[0]))
            arms[name] = {"pose": native_to_tcp(native), "joints": joints.tolist(),
                          "opening_fraction": float(np.clip(fraction, 0, 1)),
                          "commanded_opening_fraction": self.targets.get(name, {}).get("opening_fraction"),
                          "applied_opening_fraction": None if applied is None else float(applied),
                          "applied_opening_source": "unavailable" if applied is None else "native_prev_control"}
        return {"episode_id": self.episode_id, "state_version": self.native_actions,
                "sim_time_s": self.physics_steps*self.dt, "arms": arms,
                "counters": self._counters(), "terminal": bool(self.env.end_flag[0] or self.sealed)}

    def _counters(self):
        self._sync_physics_frame()
        return {"native_actions": self.native_actions, "physics_substeps": self.physics_steps,
                "sim_time_s": self.physics_steps*self.dt}

    def _camera_map(self):
        names = list(self.env.camera_manager.camera_names[0])
        result = {}
        for alias, candidates in CAMERA_ALIASES.items():
            actual = next((name for name in candidates if name in names), None)
            if actual is not None:
                result[alias] = actual
        return result

    def _geometry(self, aliases):
        import omni.replicator.core as rep
        cameras = self.env.camera_manager
        names = list(cameras.camera_names[0])
        for alias, actual in aliases.items():
            index = names.index(actual)
            if alias not in self.geometry_readers:
                camera = cameras.cameras[0][index]
                camera.initialize()
                if self.depth_enabled:
                    camera.add_distance_to_image_plane_to_frame()
                reader = rep.annotators.get("CameraParams")
                reader.attach(camera.get_render_product_path())
                self.geometry_readers[alias] = (camera, reader)
        frames = {}
        for _ in range(12):
            self.env.render()
            for alias, actual in aliases.items():
                camera, reader = self.geometry_readers[alias]
                rgb = camera.get_rgb()
                depth = camera.get_depth() if self.depth_enabled else None
                if rgb is None or (self.depth_enabled and depth is None):
                    continue
                rgb = np.asarray(rgb)[..., :3]
                try:
                    intrinsic = projection_intrinsic(reader.get_data(), rgb.shape)
                except ValueError:
                    continue
                position, quaternion = camera.get_world_pose(camera_axes="ros")
                extrinsic = matrix({"position_m": np.asarray(position).tolist(),
                                    "quaternion_wxyz": np.asarray(quaternion).tolist()})
                origin = self.env.robot_manager.scene.env_origins[0].cpu().numpy()
                extrinsic[:3, 3] -= origin
                if depth is not None:
                    depth = np.asarray(depth).squeeze().astype(np.float32)
                    if depth.shape != rgb.shape[:2]:
                        raise ValueError("calibration_unavailable: RGB/depth grids differ")
                frames[alias] = (rgb.copy(), depth, intrinsic, extrinsic)
            if len(frames) == len(aliases):
                return frames
        raise ValueError("calibration_unavailable: renderer has no matching fresh geometry frame")

    def capture(self, camera_ids=None):
        if not self.started:
            raise ValueError("not_reset: observe requires reset")
        self._sync_physics_frame()
        aliases = self._camera_map()
        selected = list(aliases) if camera_ids is None else list(camera_ids)
        if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(aliases):
            raise ValueError("invalid_camera: select distinct available camera IDs")
        key = (self.physics_steps, tuple(selected))
        if self.options.get("cache_observations", True) and key in self.capture_cache:
            self.capture_stats["cache_hits"] += 1
            return copy.deepcopy(self.capture_cache[key])
        capture_started = time.monotonic()
        before = self.physics_steps
        if self.calibration_enabled:
            values = self._geometry({name: aliases[name] for name in selected})
        else:
            raw = self.env.get_obs_batch(env_idx_list=[0], last_frame=True)[0]
            values = {name: (np.asarray(raw["vision"][aliases[name]]["color"])[..., :3].copy(),
                             None, None, None) for name in selected}
        if self.physics_steps != before:
            raise RuntimeError("capture_advanced_world: native render unexpectedly stepped physics")
        from PIL import Image
        self.snapshot_count += 1
        ident = f"{self.episode_id}-obs-{self.snapshot_count:06d}"
        folder = self.artifacts / "observations" / ident
        folder.mkdir(parents=True)
        frames = {}
        inline_rgb = self.options.get("rgb_transport") == "inline"
        persist_rgb = bool(self.options.get("persist_observations", True))
        for name, (rgb, depth, intrinsic, extrinsic) in values.items():
            rgb_path = folder / (name + ".png")
            buf = io.BytesIO()
            Image.fromarray(rgb.astype(np.uint8)).save(buf, format="PNG", compress_level=1)
            png_bytes = buf.getvalue()
            digest = hashlib.sha256(png_bytes).hexdigest()
            if persist_rgb or not inline_rgb:
                rgb_path.write_bytes(png_bytes)
            depth_path = None
            if depth is not None:
                depth_path = str(folder / (name + ".depth.npy"))
                np.save(depth_path, depth)
            height, width = rgb.shape[:2]
            frame_entry = {"rgb_path": str(rgb_path), "rgb_sha256": digest,
                           "width": width, "height": height,
                           "depth_path": depth_path, "depth_type": "optical_z" if depth is not None else None,
                           "K": intrinsic.tolist() if intrinsic is not None else None,
                           "T_episode_camera": extrinsic.tolist() if extrinsic is not None else None,
                           "geometry_available": depth is not None and intrinsic is not None,
                           "calibration_source": "render_CameraParams" if intrinsic is not None else "unavailable",
                           "pixel_coordinates": "integer_pixel_centers",
                           "native_camera_id": aliases[name], "image_transform": "identity"}
            if inline_rgb:
                import base64
                frame_entry["rgb_inline_b64"] = base64.b64encode(png_bytes).decode("ascii")
            frames[name] = frame_entry
        snapshot = {"snapshot_id": ident, "episode_id": self.episode_id,
                    "state_version": int(self.env.take_action_cnt[0]), "physics_frame": self.physics_steps,
                    "sim_time_s": self.physics_steps*self.dt, "in_flight_request_id": self.active_request,
                    "frames": frames}
        _json_write(folder / "snapshot.json", snapshot)
        self.capture_cache[key] = snapshot
        self.last_sample_frame = self.physics_steps
        self.capture_stats["native_capture_calls"] += 1
        self.capture_stats["wall_time_s"] += time.monotonic()-capture_started
        _json_write(self.artifacts / "capture-statistics.json", self.capture_stats)
        return copy.deepcopy(snapshot)

    def _plan_joint_target(self, name, robot, target, request_id):
        """Native full-pose IK plus representation continuity; no world advance."""
        manager = self.env.robot_manager
        current = np.asarray(manager.get_joint(robot)[0], dtype=float)
        key = manager.robot_key[manager.robot_list.index(robot)]
        limits = np.asarray(key.data.soft_joint_pos_limits[0, robot.arm_joint_indices].cpu().numpy(), dtype=float)
        guard = float(self.options.get("max_ik_joint_delta_rad", 1.))
        record = {"request_id": request_id, "arm_id": name, "ik": "native_curobo",
                  "requested_tcp_pose": copy.deepcopy(target),
                  "joint_names": list(robot.arm_joints_name),
                  "current_joint_positions_rad": current.tolist(),
                  "joint_limits_rad": limits.tolist(), "joint_jump_guard_rad": guard,
                  "native_ik_joint_positions_rad": None,
                  "normalized_joint_positions_rad": None,
                  "decision": "rejected", "physics_advanced": False}
        path = self.artifacts / "planning" / (request_id+"-"+name+"-"+uuid.uuid4().hex+".json")
        record["planning_record_path"] = str(path)
        try:
            if not math.isfinite(guard) or guard <= 0:
                raise ValueError("invalid_ik: joint jump guard must be positive finite radians")
            result = manager.solve_ik(target_pose=tcp_to_native(target), env_idx=0, robot=robot)
            record["native_status"] = result["status"]
            if result["status"] != "Success":
                raise ValueError(f"unreachable: native IK failed for {name}")
            if list(result.get("joint_names", robot.arm_joints_name)) != list(robot.arm_joints_name):
                raise ValueError("invalid_ik: native IK and controller joint orders differ")
            q = np.asarray(result["joint_value"], dtype=float)
            if np.isfinite(q).all():
                record["native_ik_joint_positions_rad"] = q.tolist()
            else:
                record["nonfinite_native_ik_repr"] = repr(q.tolist())
            selected, turns = _nearest_equivalent_joints(q, current, limits)
            record.update(normalized_joint_positions_rad=selected.tolist(),
                          normalization_turns=turns,
                          raw_joint_delta_rad=(q-current).tolist(),
                          normalized_joint_delta_rad=(selected-current).tolist(),
                          raw_max_joint_delta_rad=float(np.max(np.abs(q-current))),
                          max_joint_delta_rad=float(np.max(np.abs(selected-current))))
            if any(turns):
                # These are the same revolute angles, not a different IK branch.
                # Compare both FK poses in the verified URDF before dispatching.
                chain = getattr(self, "arm_chains", {}).get(name)
                if chain is None:
                    raise ValueError("invalid_kinematics: verified native arm FK unavailable")
                original_fk = _arm_fk(chain, robot.arm_joints_name, q)
                selected_fk = _arm_fk(chain, robot.arm_joints_name, selected)
                position_error = float(np.linalg.norm(original_fk[:3, 3]-selected_fk[:3, 3]))
                angle_error = float(Rotation.from_matrix(
                    original_fk[:3, :3] @ selected_fk[:3, :3].T).magnitude())
                record["fk_equivalence"] = {"position_error_m": position_error,
                                             "rotation_error_rad": angle_error,
                                             "source": "verified_native_urdf"}
                if position_error > 1e-9 or angle_error > 1e-7:
                    raise ValueError("invalid_ik: whole-turn normalization changed native FK pose")
            else:
                record["fk_equivalence"] = {"source": "unchanged_native_joint_vector"}
            if record["max_joint_delta_rad"] > guard:
                raise ValueError("joint_jump: native IK target exceeds declared guard")
            record["decision"] = "accepted"
        except Exception as error:
            record["error"] = {"type": type(error).__name__, "message": str(error)}
            _json_write(path, record)
            if isinstance(error, ValueError):
                raise ValueError(str(error)+f"; planning_diagnostics={path}; "
                                 f"normalized_joint_delta_rad={record.get('normalized_joint_delta_rad')}") from error
            raise
        _json_write(path, record)
        return selected.tolist(), record

    def step(self, targets, request_id=None, expected_version=None):
        if not self.started:
            raise ValueError("not_reset: step requires reset")
        request_id = request_id or uuid.uuid4().hex
        if not REQUEST_ID.fullmatch(request_id):
            raise ValueError("invalid_request_id")
        fingerprint = hashlib.sha256(json.dumps({"targets": targets, "expected_version": expected_version}, sort_keys=True).encode()).hexdigest()
        if request_id in self.receipts:
            old = self.receipts[request_id]
            if old[0] != fingerprint:
                raise ValueError("request_conflict: ID reused with different targets")
            return copy.deepcopy(old[1])
        if getattr(self, "fault", None) is not None:
            raise RuntimeError("ambiguous_action: native backend is faulted; reconcile before a new session")
        if self.env.end_flag[0] or self.sealed:
            raise ValueError("episode_terminated: further actions are forbidden")
        if expected_version is not None and expected_version != self.native_actions:
            raise ValueError("stale_state: expected state_version differs")
        if not isinstance(targets, list):
            raise ValueError("invalid_targets: expected a target list")
        updated = copy.deepcopy(self.targets)
        seen = set()
        for target in targets:
            if not isinstance(target, dict) or not set(target) <= {"arm_id", "pose", "opening_fraction"}:
                raise ValueError("invalid_targets: unknown target fields")
            name = target.get("arm_id")
            if name not in self.robots or name in seen:
                raise ValueError("invalid_arm: unknown, environment-owned or duplicate arm")
            seen.add(name)
            if "pose" in target:
                matrix(target["pose"])
                updated[name]["pose"] = copy.deepcopy(target["pose"])
            if "opening_fraction" in target:
                fraction = target["opening_fraction"]
                if type(fraction) not in (int, float) or not math.isfinite(fraction) or not 0 <= fraction <= 1:
                    raise ValueError("invalid_gripper: expected fraction in [0,1]")
                updated[name]["opening_fraction"] = float(fraction)
        before = self.read_state()
        manager = self.env.robot_manager
        joint_targets = copy.deepcopy(self.joint_targets)
        diagnostics = {}
        # Plan the complete policy batch before any world advance.
        for name, robot in self.robots.items():
            if updated[name]["pose"] != self.targets[name]["pose"]:
                joint_targets[name], diagnostics[name] = self._plan_joint_target(
                    name, robot, updated[name]["pose"], request_id)
            else:
                diagnostics[name] = {"held_accepted_joint_target": True}
        action = {}
        for name, robot in self.robots.items():
            action[manager.process_name(robot.arm_name)] = joint_targets[name]
            action[manager.process_name(robot.gripper_name)] = [updated[name]["opening_fraction"]]
        return self._dispatch_joint_action(
            action, targets, updated, joint_targets, diagnostics, request_id, fingerprint, before)

    def native_joint_step(self, action, request_id=None, expected_version=None):
        """One acknowledged official joint action; no IK, pose correction, or replay."""
        if not self.started:
            raise ValueError("not_reset: native_joint_step requires reset")
        request_id = request_id or uuid.uuid4().hex
        if not isinstance(request_id, str) or not REQUEST_ID.fullmatch(request_id):
            raise ValueError("invalid_request_id")
        if not isinstance(action, dict):
            raise ValueError("invalid_joint_action: expected a native joint-action dictionary")
        try:
            fingerprint = hashlib.sha256(json.dumps(
                {"operation": "native_joint_step", "action": action, "expected_version": expected_version},
                sort_keys=True, allow_nan=False).encode()).hexdigest()
        except (TypeError, ValueError) as error:
            raise ValueError("invalid_joint_action: action must contain finite JSON numbers") from error
        if request_id in self.receipts:
            old = self.receipts[request_id]
            if old[0] != fingerprint:
                raise ValueError("request_conflict: ID reused with a different native joint request")
            return copy.deepcopy(old[1])
        if getattr(self, "fault", None) is not None:
            raise RuntimeError("ambiguous_action: native backend is faulted; reconcile before a new session")
        if self.env.end_flag[0] or self.sealed:
            raise ValueError("episode_terminated: further actions are forbidden")
        if type(expected_version) is not int or expected_version != self.native_actions:
            raise ValueError("stale_state: exact native state_version required")
        manager = self.env.robot_manager
        allowed = {key for robot in self.robots.values()
                   for key in (manager.process_name(robot.arm_name), manager.process_name(robot.gripper_name))}
        if not set(action) <= allowed:
            raise ValueError("invalid_arm: native joint action contains unknown or environment-owned keys")
        before = self.read_state()
        updated, joints = copy.deepcopy(self.targets), copy.deepcopy(self.joint_targets)
        guard = float(self.options.get("max_ik_joint_delta_rad", 1.))
        if not math.isfinite(guard) or guard <= 0:
            raise ValueError("invalid_joint_action: joint jump guard must be positive finite radians")
        diagnostics, complete = {}, {}
        for name, robot in self.robots.items():
            arm_key, grip_key = manager.process_name(robot.arm_name), manager.process_name(robot.gripper_name)
            if arm_key in action:
                values = action[arm_key]
                if (not isinstance(values, list) or len(values) != len(robot.arm_joints_name)
                        or any(type(value) not in (int, float) for value in values)):
                    raise ValueError("invalid_joint_action: arm target must match named numeric joints")
                q = np.asarray(values, dtype=float)
                current = np.asarray(before["arms"][name]["joints"], dtype=float)
                key = manager.robot_key[manager.robot_list.index(robot)]
                limits = np.asarray(key.data.soft_joint_pos_limits[0, robot.arm_joint_indices].cpu().numpy(), dtype=float)
                if (q.shape != current.shape or limits.shape != (len(q), 2)
                        or not np.isfinite(np.r_[q, current, limits.flatten()]).all()
                        or np.any(limits[:, 0] > limits[:, 1])
                        or np.any(q < limits[:, 0]) or np.any(q > limits[:, 1])):
                    raise ValueError("invalid_joint_action: target outside actual native joint limits")
                delta = float(np.max(np.abs(q-current)))
                if delta > guard:
                    raise ValueError("joint_jump: native joint target exceeds declared guard")
                joints[name] = q.tolist()
            else:
                delta = float(np.max(np.abs(np.asarray(joints[name])-before["arms"][name]["joints"])))
            if grip_key in action:
                values = action[grip_key]
                if (not isinstance(values, list) or len(values) != 1 or type(values[0]) not in (int, float)
                        or not math.isfinite(values[0]) or not 0 <= values[0] <= 1):
                    raise ValueError("invalid_joint_action: gripper target requires one fraction in [0,1]")
                updated[name]["opening_fraction"] = float(values[0])
            complete[arm_key], complete[grip_key] = joints[name], [updated[name]["opening_fraction"]]
            diagnostics[name] = {"controller": "native_joint_targets", "ik": "not_called",
                                 "joint_names": list(robot.arm_joints_name),
                                 "held_accepted_joint_target": arm_key not in action,
                                 "max_joint_delta_rad": delta,
                                 "pose_target_source": "measured_after_native_joint_ack"}
        return self._dispatch_joint_action(
            complete, {"control_surface": "native_joint_step", "action": action}, updated,
            joints, diagnostics, request_id, fingerprint, before, update_pose_from_ack=True)

    def _dispatch_joint_action(self, action, targets, updated, joint_targets, diagnostics,
                               request_id, fingerprint, before, update_pose_from_ack=False):
        """The single durable world-dispatch path for both public control bindings."""
        self.env.validate_action_dict(action)
        intent = self.artifacts / "receipts" / (request_id + ".intent.json")
        if intent.exists():
            self.sealed = True
            self.fault = {"request_id": request_id, "stage": "existing_unresolved_intent", "intent": str(intent)}
            raise RuntimeError("ambiguous_action: durable intent exists without in-memory receipt; reconcile")
        _json_write(intent, {"request_id": request_id, "request_sha256": fingerprint,
                             "state_version": self.native_actions, "targets": targets,
                             "native_joint_action": action})
        physics_before = self.physics_steps
        self.capture_cache.clear()
        self.active_request = request_id
        self.intermediate_snapshots, self.dropped_samples = [], 0
        stage = "native_dispatch"
        native_before = self.native_actions
        try:
            self.env.take_action(action)
            self.active_request = None
            stage = "post_dispatch_state"
            if 0 in getattr(self.env, "unstable_envs", set()):
                raise RuntimeError("infrastructure_failure: native evaluator marked layout unstable")
            count = int(self.env.take_action_cnt[0])
            if count != self.native_actions + 1:
                raise RuntimeError("native action counter did not advance exactly once")
            self.native_actions = count
            if getattr(self, "_rua_recorder", None) is not None and getattr(self, "_rua_realtime", None) is None:
                self._rua_recorder.step(action)
            self.targets, self.joint_targets = updated, joint_targets
            after = self.read_state()
            if update_pose_from_ack:
                # These poses describe observed state; accepted q remains the hold
                # target. No Cartesian endpoint is invented and IK is not rerun.
                for name in self.robots:
                    self.targets[name]["pose"] = copy.deepcopy(after["arms"][name]["pose"])
            receipt = {"request_id": request_id, "request_sha256": fingerprint,
                       "before": before, "after": after, "native_actions": 1,
                       "physics_substeps": self.physics_steps-physics_before,
                       "actual_duration_s": (self.physics_steps-physics_before)*self.dt,
                       "terminal": after["terminal"],
                       "stop_reason": "native_terminal" if after["terminal"] else "step_completed",
                       "diagnostics": diagnostics,
                       "intermediate_snapshots": self.intermediate_snapshots,
                       "temporal_sampling": {
                           "requested_period_s": float(self.protocol.get("snapshot_period_s", .2)),
                           "quantized_period_s": max(1, math.ceil(float(self.protocol.get("snapshot_period_s", .2))/self.dt))*self.dt,
                           "sample_times_s": [s["sim_time_s"] for s in self.intermediate_snapshots],
                           "dropped_samples": self.dropped_samples,
                           "truncated": bool(self.dropped_samples)}}
            stage = "receipt_persist"
            _json_write(self.artifacts / "receipts" / (request_id + ".json"), receipt)
            stage = "receipt_return"
            reply = copy.deepcopy(receipt)
            self.receipts[request_id] = (fingerprint, receipt)
            return reply
        except BaseException as error:
            # A native exception, intermediate capture failure or receipt I/O
            # failure can occur after real motion. Never advertise it as a
            # recoverable policy error, and never dispatch another request.
            self.sealed = True
            failure = {"request_id": request_id, "request_sha256": fingerprint,
                       "stage": stage, "intent": str(intent), "may_have_advanced": True,
                       "error_type": type(error).__name__, "error_message": str(error),
                       "traceback": traceback.format_exc(),
                       "before": {"native_actions": native_before, "physics_substeps": physics_before}}
            self.fault = failure
            try:
                self._sync_physics_frame()
                failure["observed_after"] = {"native_actions": int(self.env.take_action_cnt[0]),
                                             "physics_substeps": self.physics_steps}
                self.native_actions = failure["observed_after"]["native_actions"]
            except BaseException as counter_error:
                failure["counter_error"] = str(counter_error)
            try:
                _json_write(self.artifacts / "receipts" / (request_id + ".failure.json"), failure)
            except BaseException as persist_error:
                # The original intent is already durable even if the disk can
                # no longer accept a separate failure record.
                try:
                    sys.stderr.write(json.dumps({"ambiguous_action": failure, "failure_persist_error": str(persist_error)})+"\n")
                    sys.stderr.flush()
                except BaseException:
                    pass
            raise RuntimeError(f"ambiguous_action: native request {request_id} failed at {stage}; "
                               "backend faulted, do not replay") from error
        finally:
            self.active_request = None

    def realtime_spend(self, seconds, what="model"):
        if not self.started or getattr(self, "_rua_realtime", None) is None:
            return {"steps": 0, "ended": bool(self.env.end_flag[0]) if hasattr(self, "env") else False, "unstable": False, "waits": [], "after": None}
        self._rua_realtime.spend(float(seconds), what=str(what))
        waits = self._rua_realtime.waits()
        self._sync_physics_frame()
        self.capture_cache.clear()
        unstable = 0 in getattr(self.env, "unstable_envs", set())
        ended = bool(self.env.end_flag[0]) or unstable
        after = self.read_state() if not unstable else None
        return {
            "steps": sum(int(w.get("steps", 0)) for w in waits),
            "ended": ended,
            "unstable": unstable,
            "waits": waits,
            "after": after,
        }

    def finalize(self, reason="finish"):
        if self.result is not None:
            return copy.deepcopy(self.result)
        if not self.started:
            raise ValueError("not_reset: finalize requires reset")
        if getattr(self, "fault", None) is not None:
            reason = "ambiguous_action"
        if reason in {"infrastructure_failure", "native_crash", "runtime_timeout", "ambiguous_action"}:
            self.sealed = True
            counters = ({"native_actions": self.native_actions, "physics_substeps": self.physics_steps,
                         "sim_time_s": self.physics_steps*self.dt}
                        if getattr(self, "fault", None) is not None else self._counters())
            self.result = {"success": None, "score": None, "terminal_reason": reason,
                           "counters": counters, "benchmark": "robodojo",
                           "native_action_budget": int(self.env.step_lim)}
            if getattr(self, "_rua_recorder", None) is not None and not getattr(self, "_rua_saved", False):
                try:
                    self._rua_recorder.abandon()
                except Exception:
                    pass
                self._rua_saved = True
            _json_write(self.artifacts / "private-outcome.json", self.result)
            return copy.deepcopy(self.result)
        if not self.env.end_flag[0]:
            reward = float(self.env.reward_manager.get_reward(final_check=True)[0])
            self.env.success[0] = reward > 1-1e-3
            self.env.end_flag[0] = True
        self.sealed = True
        success = bool(self.env.success[0])
        # Official run_eval reports per-episode scores in [0, 1]: success
        # always earns 1, while a failed task's registered process score is
        # expressed in percentage points and divided by 100. No score hook
        # means a failed episode earns 0 (eval_env.py:790-805).
        process_scores = self.env.reward_manager.get_score() if hasattr(self.env, "get_score") else None
        score = 1.0 if success else 0.0
        if not success and process_scores is not None:
            score = float(process_scores[0]) / 100.0
        self.result = {"success": success, "score": score, "terminal_reason": reason,
                       "counters": self._counters(), "benchmark": "robodojo",
                       "native_action_budget": int(self.env.step_lim)}
        if getattr(self, "_rua_recorder", None) is not None and not getattr(self, "_rua_saved", False):
            self._rua_recorder.save(self.artifacts / "rua_states.npz", self.artifacts / "rua_scene.usdc")
            self._rua_saved = True
        _json_write(self.artifacts / "private-outcome.json", self.result)
        _json_write(self.artifacts / "capture-statistics.json", self.capture_stats)
        return copy.deepcopy(self.result)

    def close(self):
        if self.closed:
            return
        self.closed = True
        _json_write(self.artifacts / "capture-statistics.json", self.capture_stats)
        for camera, reader in self.geometry_readers.values():
            reader.detach()
            camera.pause()
        if hasattr(self, "env"):
            self.env.close()
        if hasattr(self, "app"):
            self.app.close()
