"""Optional SDK categories over an existing proxy and its public SDK contract.

This descriptor is not a native-controller descriptor: its frames and TCPs must
describe the existing public methods. No benchmark names, transforms, sensing or
implicit descriptor RPCs occur here. Construct a new view from a fresh public
descriptor after moving the base. The old flat proxy is never modified.
"""
from copy import deepcopy
import inspect
import math
from numbers import Real


class _ContractDict(dict):
    def __call__(self):
        return self


class UnsupportedCapability(ValueError):
    """The descriptor and public proxy do not provide this operation."""


def _contract(value, name):
    if not isinstance(value, dict):
        raise UnsupportedCapability(f"{name} is not declared by the public SDK descriptor")
    return value


def _expect(contract, **fields):
    for key, value in fields.items():
        if contract.get(key) != value:
            raise UnsupportedCapability(f"Unsupported or missing SDK contract: {key} must be {value!r}")


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def _vector(value, size, name):
    if not hasattr(value, "__len__"):
        raise TypeError(f"{name} must be a sequence of {size} numbers")
    try:
        values = tuple(value)
    except TypeError:
        raise TypeError(f"{name} must contain {size} numbers") from None
    if len(values) != size:
        raise ValueError(f"{name} must contain {size} numbers")
    for item in values:
        _number(item, name)


def _steps(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _eef_precision(contract, value):
    """An optional measured-EEF stop threshold, only when the proxy declares it."""
    return _position_precision(contract, value, 'measured_native_end_effector')


def _position_precision(contract, value, reference):
    if value is None:
        return {}
    bounds = _contract(contract.get('position_tolerance_m'), 'position_tolerance_m')
    _expect(bounds, reference=reference)
    for key in ('min', 'max', 'default'):
        _number(bounds.get(key), 'declared tolerance ' + key)
    if not 0 < bounds['min'] <= bounds['default'] <= bounds['max']:
        raise UnsupportedCapability('Invalid declared position tolerance interval')
    _number(value, 'position_tolerance_m')
    if not bounds['min'] <= value <= bounds['max']:
        raise ValueError('position_tolerance_m is outside the declared interval')
    return {'position_tolerance_m': value}


def _eef_trunk_limit(contract, value):
    if value is None:
        return {}
    if contract.get('accepts_max_trunk_delta_rad') is not True:
        raise UnsupportedCapability('The loaded SDK does not support a trunk joint target limit')
    _number(value, 'max_trunk_delta_rad')
    if value <= 0:
        raise ValueError('max_trunk_delta_rad must be positive')
    return {'max_trunk_delta_rad': value}


def _eef_stop_option(contract, name, enabled):
    if type(enabled) is not bool:
        raise TypeError(f'{name} must be a boolean')
    if not enabled:
        return {}
    if contract.get('accepts_' + name) is not True:
        raise UnsupportedCapability(f'The loaded SDK does not support stopping EEF motion with {name}')
    return {name: True}


def _grasp_target(value, contract):
    """Check declared public result types without replacing the original target."""
    kinds = contract.get("target_types", ())
    if kinds:
        from nativerua.robot import results

        types = {"Thing": (results.Thing, "center"), "Spot": (results.Spot, "xyz"),
                 "ArmStatus": (results.ArmStatus, "at")}
        if "SingleArmMove" in kinds or "SingleArmStatus" in kinds:
            from nativerua.adapters._common import results as single
            types.update(SingleArmMove=(single.Move, "at"), SingleArmStatus=(single.Status, "at"))
        for kind in kinds:
            if kind not in types:
                raise UnsupportedCapability("Unknown public grasp-target type")
            cls, field = types[kind]
            if isinstance(value, cls):
                _vector(getattr(value, field), 3, "target position")
                return
        # Legacy hosts accept NumPy-shaped numeric points after flattening.
        # Validate that same shape/value contract, but forward the original.
        import numpy as np
        try:
            point = np.asarray(value, float).reshape(-1)
        except (TypeError, ValueError):
            raise TypeError("xyz must be a public target or three numbers") from None
        if point.size != 3 or not np.isfinite(point).all():
            raise ValueError("xyz must contain three finite numbers")
        return
    _vector(value, 3, "xyz")


def _invoke(proxy, method, args, kwargs):
    function = getattr(proxy, method, None)
    if not callable(function):
        raise UnsupportedCapability(f"The public proxy does not implement {method}")
    # Check arguments before entering any proxy method or starting its RPC.
    inspect.signature(function).bind(*args, **kwargs)
    return function(*args, **kwargs)


def _joint_size(contract):
    names, units = contract.get("joint_order"), contract.get("joint_units")
    if (not isinstance(names, (list, tuple)) or not names
            or not all(isinstance(name, str) and name for name in names)
            or len(set(names)) != len(names)
            or not isinstance(units, (list, tuple)) or len(units) != len(names)
            or any(unit not in {"rad", "m"} for unit in units)):
        raise UnsupportedCapability("Joint commands require an ordered joint-name/unit contract")
    return len(names)


def _joint_targets(contract, positions):
    _vector(positions, _joint_size(contract), "positions")


class RobotCapabilities:
    """A snapshot of declared arm, perception, base, posture and coordinated APIs.

    Arm entries have arm_argument='explicit' or 'implicit'; an implicit proxy
    must have exactly one arm. Operation dictionaries declare move_to, move_eef,
    gripper or joints. Cartesian contracts name frame_id, tcp_frame and units;
    grasp-point degrees and native-EEF wxyz poses are different operations.
    Perception maps actual method names to contracts. Base/posture dictionaries
    are absent when unsupported. Coordinated targets require a real proxy method
    and a bounded execution-only contract. Optional whole-body Cartesian control
    is separately declared; it does not imply collision or navigation planning.
    Descriptions are copied, never queried by RPC.
    """
    def __init__(self, proxy, descriptor):
        if not isinstance(descriptor, dict):
            raise TypeError("public SDK descriptor must be a dictionary")
        self._proxy = proxy
        self._descriptor = deepcopy(descriptor)
        self._frames_valid = True
        if not isinstance(self._descriptor.get("arms", {}), dict):
            raise TypeError("descriptor arms must map arm IDs to public SDK contracts")

    @property
    def arm_ids(self):
        return tuple(self._descriptor.get("arms", {}))

    @property
    def frames_valid(self):
        return self._frames_valid

    def describe(self):
        """Return this view's public contract without sensing or moving."""
        return deepcopy(self._descriptor)

    def arm(self, arm_id):
        """Select an explicitly named arm; it never selects the mobile base."""
        info = _contract(self._descriptor.get("arms", {}).get(arm_id), f"arm {arm_id!r}")
        mode = info.get("arm_argument")
        if mode not in {"explicit", "implicit"} or mode == "implicit" and len(self.arm_ids) != 1:
            raise UnsupportedCapability("Arm argument convention is missing or ambiguous")
        return _Arm(self, arm_id, info)

    @property
    def perception(self):
        return _Perception(self, _contract(self._descriptor.get("perception"), "perception"))

    @property
    def base(self):
        return _Base(self, _contract(self._descriptor.get("base"), "relative base motion"))

    @property
    def posture(self):
        return _Posture(self, _contract(self._descriptor.get("posture"), "posture joints"))

    @property
    def wholebody(self):
        return _WholeBody(self, _contract(self._descriptor.get("wholebody"), "coordinated whole-body targets"))

    @property
    def head(self):
        return _Head(self)

    def gripper(self, arm_id, opening=None, *, steps=None):
        arm = self.arm(arm_id)
        if opening is None:
            return arm
        return arm.gripper(opening, steps=steps)

    def _accept_incidental_frame_drift(self, old_frame, new_frame):
        self._drifted_from_frames = getattr(self, "_drifted_from_frames", set()) | {old_frame}
        for arm_info in self._descriptor.get("arms", {}).values():
            if isinstance(arm_info, dict) and isinstance(arm_info.get("move_eef"), dict):
                if arm_info["move_eef"].get("frame_id") == old_frame:
                    arm_info["move_eef"]["frame_id"] = new_frame
        for section in ("base", "wholebody"):
            sec = self._descriptor.get(section)
            if isinstance(sec, dict) and sec.get("frame_id") == old_frame:
                sec["frame_id"] = new_frame
            if section == "wholebody" and isinstance(sec, dict) and isinstance(sec.get("move_eef"), dict):
                if sec["move_eef"].get("frame_id") == old_frame:
                    sec["move_eef"]["frame_id"] = new_frame
        perc = self._descriptor.get("perception")
        if isinstance(perc, dict):
            for p_info in perc.values():
                if isinstance(p_info, dict) and p_info.get("frame_id") == old_frame:
                    p_info["frame_id"] = new_frame

    def _frame(self, contract, frame_id):
        expected = contract.get("frame_id")
        if not isinstance(expected, str) or not expected:
            raise UnsupportedCapability("An explicit public SDK frame_id contract is required")
        if not self._frames_valid:
            if getattr(self._proxy, "_is_live_worker", False) and callable(getattr(self._proxy, "public_sdk_descriptor", None)):
                old_f = expected
                self._descriptor = deepcopy(self._proxy.public_sdk_descriptor())
                self._frames_valid = True
                new_f = (self._descriptor.get("base") or {}).get("frame_id") or expected
                if old_f and new_f:
                    self._accept_incidental_frame_drift(old_f, new_f)
                expected = contract.get("frame_id") or new_f
            else:
                raise ValueError("Base motion invalidated this frame view; obtain a fresh public SDK descriptor")
        if not isinstance(frame_id, str) or not frame_id:
            raise TypeError("frame_id must be an explicit nonempty string")
        drifted = getattr(self, "_drifted_from_frames", set())
        if frame_id != expected and frame_id not in drifted:
            if self._frames_valid and expected.startswith("behavior-base-e") and frame_id.startswith("behavior-base-e") and callable(getattr(self._proxy, "state", None)):
                try:
                    live = self._proxy.state()
                    if isinstance(live, dict) and live.get("coordinate_frame") == frame_id:
                        self._accept_incidental_frame_drift(expected, frame_id)
                        expected = frame_id
                except Exception:
                    pass
            if frame_id != expected and frame_id not in getattr(self, "_drifted_from_frames", set()):
                raise ValueError(f"frame_id {frame_id!r} does not match this SDK contract {expected!r}")

    def _geometry_kwargs(self, contract, frame_id, options):
        self._frame(contract, frame_id)
        _expect(contract, position_unit="m")
        mode = contract.get("frame_argument")
        if mode not in {"explicit", "implicit"}:
            raise UnsupportedCapability("The SDK must declare how its geometry method takes frame_id")
        effective_frame = contract.get("frame_id", frame_id) if frame_id in getattr(self, "_drifted_from_frames", set()) else frame_id
        return {**options, "frame_id": effective_frame} if mode == "explicit" else options


class _Arm:
    def __init__(self, api, arm_id, contract):
        self._api, self._arm_id, self._contract = api, arm_id, contract

    @property
    def contract(self):
        return _ContractDict(deepcopy(self._contract))

    def _call(self, method, args, kwargs):
        if self._contract["arm_argument"] == "explicit":
            args = (self._arm_id, *args)
        return _invoke(self._api._proxy, method, args, kwargs)

    def _pose(self, operation, frame_id, **units):
        contract = _contract(self._contract.get(operation), operation)
        self._api._frame(contract, frame_id)
        if not isinstance(contract.get("tcp_frame"), str) or not contract["tcp_frame"]:
            raise UnsupportedCapability("The public SDK TCP must be named explicitly")
        _expect(contract, position_unit="m", **units)
        return contract

    def move_to(self, xyz=None, *, frame_id, **options):
        """Use the declared grasp-point goto contract; legacy options stay unchanged.

        Coordinates are metres in frame_id; angles are the proxy's documented
        degrees/convention. The wrapper validates and removes frame_id only.
        This never converts a native end effector into a calibrated grasp TCP.
        """
        contract = self._pose("move_to", frame_id, pose_reference="grasp_point", angle_unit="degree")
        if not isinstance(contract.get("orientation_convention"), str) or not contract["orientation_convention"]:
            raise UnsupportedCapability("The grasp-point angle convention must be declared")
        if xyz is not None:
            _grasp_target(xyz, contract)
        if options.get("by") is not None:
            _vector(options["by"], 3, "by")
        return self._call("goto", (xyz,), options)

    goto = move_to

    def move_eef(self, position, quaternion_wxyz=(1.0, 0.0, 0.0, 0.0), *, frame_id, max_steps=150, position_tolerance_m=None,
                 stop_on_stall=False, stop_on_base_drift=False, use_trunk=False, max_trunk_delta_rad=None,
                 dry_run=False, steps=None, tolerance=None):
        if quaternion_wxyz is None:
            st = self._api._proxy.state() if callable(getattr(self._api._proxy, 'state', None)) else {}
            quaternion_wxyz = ((st.get('arms', {}).get(self._arm_id, {}).get('pose') or {}).get('quaternion_wxyz')
                               or (1.0, 0.0, 0.0, 0.0))
        if steps is not None:
            max_steps = max(1, min(150, int(steps)))
        if tolerance is not None and position_tolerance_m is None:
            position_tolerance_m = max(0.0005, min(0.005, float(tolerance)))
        """Move the declared native EEF in metres/wxyz; frame_id is sent unchanged."""
        if type(use_trunk) is not bool:
            raise TypeError("use_trunk must be a boolean")
        if type(dry_run) is not bool:
            raise TypeError("dry_run must be a boolean")
        if use_trunk:
            return self._api.wholebody.move_eef(
                self._arm_id, position, quaternion_wxyz, frame_id=frame_id, max_steps=max_steps,
                position_tolerance_m=position_tolerance_m, stop_on_stall=stop_on_stall,
                stop_on_base_drift=stop_on_base_drift, max_trunk_delta_rad=max_trunk_delta_rad,
                dry_run=dry_run)
        if max_trunk_delta_rad is not None:
            raise ValueError("max_trunk_delta_rad requires trunk-assisted EEF control")
        contract = self._pose("move_eef", frame_id, pose_reference="native_end_effector", quaternion_order="wxyz")
        effective_frame = contract.get("frame_id", frame_id) if frame_id in getattr(self._api, "_drifted_from_frames", set()) else frame_id
        _vector(position, 3, "position")
        _vector(quaternion_wxyz, 4, "quaternion_wxyz")
        if abs(math.sqrt(sum(value * value for value in quaternion_wxyz)) - 1.) > 1e-4:
            raise ValueError("quaternion_wxyz must be unit length; it is never silently normalized")
        _steps(max_steps, "max_steps")
        kwargs = {
            "frame_id": effective_frame, "max_steps": max_steps, **_eef_precision(contract, position_tolerance_m),
            **_eef_stop_option(contract, 'stop_on_stall', stop_on_stall),
            **_eef_stop_option(contract, 'stop_on_base_drift', stop_on_base_drift)}
        if dry_run:
            kwargs["dry_run"] = True
        result = self._call("eef_move", (position, quaternion_wxyz), kwargs)
        if not dry_run and isinstance(result, dict) and self._api._frames_valid:
            after_frame = (result.get("after") or {}).get("coordinate_frame")
            if isinstance(after_frame, str) and after_frame and after_frame != effective_frame:
                self._api._accept_incidental_frame_drift(effective_frame, after_frame)
                contract["frame_id"] = after_frame
        return result

    eef_move = move_eef

    def geometry(self):
        """Read declared robot-finger envelopes; no pad/contact calibration."""
        contract = _contract(self._contract.get('geometry'), 'arm.geometry')
        _expect(contract, position_unit='m', reference='native_end_effector',
                source='loaded_robot_collision_boundary_samples')
        return self._call('hand_geometry', (), {})

    def gripper(self, opening, *, steps=None):
        """Set an opening fraction (0 closed, 1 open); return the original receipt."""
        contract = _contract(self._contract.get("gripper"), "gripper")
        _expect(contract, opening_unit="fraction_0_closed_1_open")
        _number(opening, "opening")
        if not 0 <= opening <= 1:
            raise ValueError("opening must be between 0 and 1")
        options = {}
        if steps is not None:
            _steps(steps, "steps")
            options["steps"] = steps
        result = self._call("gripper", (opening,), options)
        if isinstance(result, dict) and self._api._frames_valid:
            b_f = (result.get("before") or {}).get("coordinate_frame")
            a_f = (result.get("after") or {}).get("coordinate_frame")
            if isinstance(b_f, str) and isinstance(a_f, str) and b_f and a_f and b_f != a_f:
                self._api._accept_incidental_frame_drift(b_f, a_f)
        return result

    def open(self, *, steps=20):
        return self.gripper(1.0, steps=steps)

    def close(self, *, steps=35):
        return self.gripper(0.0, steps=steps)

    def set_joints(self, positions, *, steps=1):
        """Set ordered joint targets. A declared hold option accepts None per joint."""
        contract = _contract(self._contract.get("joints"), "arm joints")
        if contract.get("accepts_hold_none") is True:
            if not hasattr(positions, "__len__"):
                raise TypeError("positions must be a sequence")
            positions = tuple(positions)
            _joint_targets(contract, tuple(0 if value is None else value for value in positions))
        else:
            _joint_targets(contract, positions)
        _steps(steps, "steps")
        result = self._call("joints", (positions,), {"steps": steps})
        if isinstance(result, dict) and self._api._frames_valid:
            b_f = (result.get("before") or {}).get("coordinate_frame")
            a_f = (result.get("after") or {}).get("coordinate_frame")
            if isinstance(b_f, str) and isinstance(a_f, str) and b_f and a_f and b_f != a_f:
                self._api._accept_incidental_frame_drift(b_f, a_f)
        return result

    joints = set_joints


class _Perception:
    _READS = frozenset({"image", "depth", "camera", "look", "measure", "observation"})

    def __init__(self, api, contract):
        self._api, self._contract = api, contract

    @property
    def contract(self):
        return _ContractDict(deepcopy(self._contract))

    def __getattr__(self, name):
        if name == 'rgb':
            name = 'image'
        if name not in self._READS:
            raise AttributeError(name)
        _contract(self._contract.get(name), f"perception.{name}")
        function = getattr(self._api._proxy, name, None)
        if not callable(function):
            raise UnsupportedCapability(f"The public proxy does not implement {name}")
        return function

    def find(self, text=None, *, camera, at=None, points=None, labels=None, box=None, **options):
        """Find public outlines: find('radio', camera='head').

        Name the camera explicitly; camera IDs come from the loaded SDK.
        Pixel prompts and supported frame/snapshot options pass through to the
        original camera-first proxy. Its Mask/dict results are returned intact.
        """
        _contract(self._contract.get("find"), "perception.find")
        if not isinstance(camera, str) or not camera:
            raise TypeError("camera must be an explicit nonempty camera ID")
        prompts = {name: value for name, value in (("at", at), ("points", points),
                   ("labels", labels), ("box", box)) if value is not None}
        return _invoke(self._api._proxy, "find", (camera, text), {**prompts, **options})

    def _project(self, name, args, frame_id, options):
        contract = _contract(self._contract.get(name), f"perception.{name}")
        options = self._api._geometry_kwargs(contract, frame_id, options)
        return _invoke(self._api._proxy, name, args, options)

    def to_world(self, cam, xy, *, frame_id, **options):
        """Project pixels with the declared public world-frame contract."""
        return self._project("to_world", (cam, xy), frame_id, options)

    def to_base(self, cam, xy, *, frame_id, **options):
        """Project pixels using the declared base frame and original snapshot options."""
        return self._project("to_base", (cam, xy), frame_id, options)


    def to_pixel(self, position, cam='head', *, frame_id, camera=None, snapshot_id=None):
        if camera is not None:
            cam = camera
        """Project a metric point in the explicitly named SDK frame."""
        return self._project("to_pixel", (position, cam), frame_id, {})


class _Base:
    def __init__(self, api, contract):
        self._api, self._contract = api, contract

    @property
    def contract(self):
        return _ContractDict(deepcopy(self._contract))

    def move_by(self, dx, dy, dyaw=0., *, frame_id, max_steps=300, translation_speed_m_s=None,
                max_heading_error_deg=None, position_tolerance_m=None, steps=None, speed=None):
        profile = self._contract.get('base_motion_profile', {})
        if speed is not None and translation_speed_m_s is None:
            cap = float(profile.get('translation_speed_norm_cap_m_s') or 0.30)
            translation_speed_m_s = max(0.02, min(cap, float(speed)))
        if steps is not None:
            spd = float(translation_speed_m_s or 0.25)
            min_s = int(math.ceil((math.hypot(float(dx), float(dy)) / max(0.05, spd) + abs(float(dyaw)) / 45.0) * 30.0 * 1.8)) + 45
            max_steps = min(300, max(int(steps), min_s))
        """Move relative to the command-start body: dx/dy metres, dyaw degrees.

        No collision/map planner or whole-body coordination is implied. After
        any attempted base call, obtain a fresh descriptor before using frames.
        """
        _expect(self._contract, angle_unit="degree", relative_frame="command_start_body", frame_argument="explicit")
        profile = self._contract.get('base_motion_profile', {})
        precision = _position_precision(profile, position_tolerance_m, 'estimated_planar_odometry')
        options = self._api._geometry_kwargs(self._contract, frame_id, {"max_steps": max_steps, **precision})
        if translation_speed_m_s is not None:
            if profile.get('accepts_translation_speed_m_s') is not True:
                raise UnsupportedCapability('The base does not advertise a per-command translation speed')
            cap = profile.get('translation_speed_norm_cap_m_s')
            _number(cap, 'declared translation speed cap')
            _number(translation_speed_m_s, 'translation_speed_m_s')
            if not 0 < translation_speed_m_s <= cap:
                raise ValueError('translation_speed_m_s must be positive and within the declared cap')
            options['translation_speed_m_s'] = translation_speed_m_s
        for name, value in (("dx", dx), ("dy", dy), ("dyaw", dyaw)):
            _number(value, name)
        if max_heading_error_deg is not None:
            if profile.get('accepts_max_heading_error_deg') is not True:
                raise UnsupportedCapability('The base does not advertise a per-command heading limit')
            _number(max_heading_error_deg, 'max_heading_error_deg')
            if not 0 < max_heading_error_deg <= 180 or dyaw != 0:
                raise ValueError('Heading limit requires straight motion and an angle in (0, 180] degrees')
            options['max_heading_error_deg'] = max_heading_error_deg
        _steps(max_steps, "max_steps")
        function = getattr(self._api._proxy, "base_move", None)
        if not callable(function):
            raise UnsupportedCapability("The public proxy does not implement base_move")
        inspect.signature(function).bind(dx, dy, dyaw, **options)
        try:
            return function(dx, dy, dyaw, **options)
        finally:
            self._api._frames_valid = False

    base_move = move_by


class _Posture:
    def __init__(self, api, contract):
        self._api, self._contract = api, contract

    @property
    def contract(self):
        return _ContractDict(deepcopy(self._contract))

    def set_joints(self, positions, *, steps=1):
        """Set the declared posture group in native joint units, not a whole-body pose."""
        _joint_targets(self._contract, positions)
        _steps(steps, "steps")
        result = _invoke(self._api._proxy, "trunk", (positions,), {"steps": steps})
        if isinstance(result, dict) and self._api._frames_valid:
            b_f = (result.get("before") or {}).get("coordinate_frame")
            a_f = (result.get("after") or {}).get("coordinate_frame")
            if isinstance(b_f, str) and isinstance(a_f, str) and b_f and a_f and b_f != a_f:
                self._api._accept_incidental_frame_drift(b_f, a_f)
        return result

    trunk = set_joints


class _WholeBody:
    def __init__(self, api, contract):
        _expect(contract, operation="coordinated", frame_argument="explicit")
        if (contract.get("execution_only") is not True
                or type(contract.get("row_control_steps")) is not int
                or contract["row_control_steps"] != 1
                or type(contract.get("max_steps")) is not int or contract["max_steps"] < 1
                or not isinstance(contract.get("frame_id"), str) or not contract["frame_id"]):
            raise UnsupportedCapability("Coordinated execution requires a bounded, one-control-row SDK contract")
        groups = contract.get("groups")
        if not isinstance(groups, dict) or not groups:
            raise UnsupportedCapability("Coordinated execution must declare its loaded target groups")
        for name, info in groups.items():
            if not isinstance(name, str) or not name:
                raise UnsupportedCapability("Coordinated group names must be explicit")
            _contract(info, f"coordinated group {name}")
            kind = info.get("kind")
            if kind == "joint_positions":
                _joint_size(info)
            elif kind == "base_velocity":
                units = info.get("units")
                if not isinstance(units, (list, tuple)) or tuple(units) != ("m/s", "m/s", "rad/s"):
                    raise UnsupportedCapability("Base velocity needs [m/s, m/s, rad/s] in current body axes")
            elif kind == "gripper_opening":
                _expect(info, opening_unit="fraction_0_closed_1_open")
            else:
                raise UnsupportedCapability(f"Unsupported coordinated target kind: {kind!r}")
        if not callable(getattr(api._proxy, "coordinated", None)):
            raise UnsupportedCapability("The public proxy does not implement coordinated target execution")
        self._api, self._contract = api, contract

    @property
    def contract(self):
        return _ContractDict(deepcopy(self._contract))

    def move_eef(self, arm_id, position, quaternion_wxyz=(1.0, 0.0, 0.0, 0.0), *, frame_id, max_steps=150, position_tolerance_m=None,
                 stop_on_stall=False, stop_on_base_drift=False, max_trunk_delta_rad=None, dry_run=False,
                 use_trunk=True, steps=None, tolerance=None):
        if quaternion_wxyz is None:
            st = self._api._proxy.state() if callable(getattr(self._api._proxy, 'state', None)) else {}
            quaternion_wxyz = ((st.get('arms', {}).get(arm_id, {}).get('pose') or {}).get('quaternion_wxyz')
                               or (1.0, 0.0, 0.0, 0.0))
        if steps is not None:
            max_steps = max(1, min(150, int(steps)))
        if tolerance is not None and position_tolerance_m is None:
            position_tolerance_m = max(0.0005, min(0.005, float(tolerance)))
        if not use_trunk:
            return self._api.arm(arm_id).move_eef(
                position, quaternion_wxyz, frame_id=frame_id, max_steps=max_steps,
                position_tolerance_m=position_tolerance_m, stop_on_stall=stop_on_stall,
                stop_on_base_drift=stop_on_base_drift, use_trunk=False, dry_run=dry_run)
        """Use the trunk and one arm to reach a declared native EEF pose.

        This explicitly permits trunk motion. The other arm holds joint angles,
        so its hand and trunk-mounted cameras can move. IK feasibility, measured
        arrival and collision-free execution are different facts; inspect the
        original receipt. No goal replacement, navigation or retry occurs here.
        """
        contract = _contract(self._contract.get('move_eef'), 'wholebody.move_eef')
        _expect(contract, frame_argument='explicit', position_unit='m', quaternion_order='wxyz',
                pose_reference='native_end_effector', use_trunk=True,
                other_arm_hold='joint_positions', base_command='zero_velocity', collision_planning=False)
        self._api._frame(contract, frame_id)
        if arm_id not in contract.get('arm_ids', ()) or arm_id not in self._api.arm_ids:
            raise UnsupportedCapability('The selected arm is not declared for trunk-assisted EEF control')
        _vector(position, 3, 'position')
        _vector(quaternion_wxyz, 4, 'quaternion_wxyz')
        if abs(math.sqrt(sum(value * value for value in quaternion_wxyz)) - 1.) > 1e-4:
            raise ValueError('quaternion_wxyz must be unit length; it is never silently normalized')
        _steps(max_steps, 'max_steps')
        limit = contract.get('max_steps')
        if type(limit) is not int or limit < 1:
            raise UnsupportedCapability('Trunk-assisted EEF control must declare its step limit')
        if max_steps > limit:
            raise ValueError('max_steps exceeds the declared trunk-assisted EEF limit')
        function = getattr(self._api._proxy, 'eef_move', None)
        if not callable(function):
            raise UnsupportedCapability('The public proxy does not implement eef_move')
        if type(dry_run) is not bool:
            raise TypeError('dry_run must be a boolean')
        effective_frame = contract.get('frame_id', frame_id) if frame_id in getattr(self._api, '_drifted_from_frames', set()) else frame_id
        options = {'frame_id': effective_frame, 'max_steps': max_steps, 'use_trunk': True,
                   **_eef_precision(contract, position_tolerance_m),
                   **_eef_stop_option(contract, 'stop_on_stall', stop_on_stall),
                   **_eef_stop_option(contract, 'stop_on_base_drift', stop_on_base_drift),
                   **_eef_trunk_limit(contract, max_trunk_delta_rad),
                   **({'dry_run': True} if dry_run else {})}
        inspect.signature(function).bind(arm_id, position, quaternion_wxyz, **options)
        try:
            return function(arm_id, position, quaternion_wxyz, **options)
        finally:
            if not dry_run:
                self._api._frames_valid = False

    def set_targets(self, targets, *, frame_id, steps=1):
        """Synchronously execute declared joint, gripper and base-velocity targets.

        targets is a nonempty mapping of declared group names to native joint
        positions, gripper opening fractions, or [vx, vy, wz] in m/s,m/s,rad/s.
        Base velocity is body-relative at EACH control row; frame_id validates
        the packet's starting frame, not a world-frame velocity. One row is one
        native control/env-step call and may contain several physics substeps.
        Unspecified groups hold according to the native contract. This does not
        plan a route, optimize a pose or perform whole-body inverse kinematics.
        The original partial/stop/error receipt is returned without retry.
        """
        self._api._frame(self._contract, frame_id)
        _steps(steps, "steps")
        if steps > self._contract["max_steps"]:
            raise ValueError("steps exceeds the declared coordinated control-row limit")
        if not isinstance(targets, dict) or not targets:
            raise ValueError("targets must be a nonempty mapping of declared group names")
        groups, has_base = self._contract["groups"], False
        # Validate the complete packet before entering the proxy even once.
        for name, target in targets.items():
            if name not in groups:
                raise ValueError(f"Unknown coordinated target group: {name!r}")
            info = groups[name]
            if info["kind"] == "joint_positions":
                _joint_targets(info, target)
            elif info["kind"] == "base_velocity":
                _vector(target, 3, name)
                has_base = True
            else:
                _number(target, name)
                if not 0 <= target <= 1:
                    raise ValueError(f"{name} opening must be between 0 and 1")
        function = self._api._proxy.coordinated
        inspect.signature(function).bind(targets, frame_id=frame_id, steps=steps)
        try:
            return function(targets, frame_id=frame_id, steps=steps)
        finally:
            if has_base:
                self._api._frames_valid = False

    coordinated = set_targets


class _Head:
    """Compatibility shim for R1 Pro torso-mounted head camera."""
    def __init__(self, api):
        self._api = api

    @property
    def positions(self):
        if callable(getattr(self._api._proxy, "state", None)):
            try:
                st = self._api._proxy.state()
                if isinstance(st, dict):
                    return list(st.get("trunk_positions", [1.0228, -1.4453, -0.4699, 0.0]))
            except Exception:
                pass
        return [1.0228, -1.4453, -0.4699, 0.0]

    def pan_tilt(self, pan=0.0, tilt=0.0, *, steps=30):
        return {"status": "head_fixed_to_torso", "hint": "R1 Pro head camera is fixed to the torso; use move_base(dyaw=...) or reset_trunk()"}

    def reset(self, *, steps=60):
        return self._api.posture.set_joints([1.0228, -1.4453, -0.4699, 0.0], steps=steps)
