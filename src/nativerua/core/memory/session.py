"""Public evidence memory connected to the shared NativeRUA harness."""
import sqlite3
import math
from copy import deepcopy

from nativerua.resources import RESOURCE_ROOT
from nativerua.core.memory.store import MemoryService, _public

from nativerua.core.runtime.kernel import Stop


# These public proxies implement the common state/motion/gripper contract.
# A future proxy must publish its contract before gaining these capability names.
PUBLIC_ROBOT_PROXIES = (
    "nativerua.robot.proxy",
    "nativerua.adapters.libero.proxy",
    "nativerua.adapters.robocasa.proxy",
    "nativerua.adapters.robotwin.proxy",
    "nativerua.adapters.robodojo.clean.proxy",
)


def public_sdk_capabilities(session):
    describe = getattr(session, "public_capabilities", None)
    if callable(describe):
        capabilities = describe()
        if not isinstance(capabilities, dict) or any(type(value) is not bool for value in capabilities.values()):
            raise ValueError("Public SDK capabilities must map names to boolean values")
        return dict(capabilities)
    proxy = getattr(session, "proxy", None)
    known = proxy in PUBLIC_ROBOT_PROXIES
    segmentation = bool(getattr(session, "perception", False))
    measurement = known and segmentation
    return {"seg": segmentation, "public_robot_sdk": known,
            "state": known, "motion": known, "gripper": known,
            "measure": measurement}


class MemorySession:
    def __init__(self, session, episode_id):
        self.session = session
        self.episode_id = episode_id
        self.memory = None
        self.decision = None
        self._cell_calls = 0
        self.attach = None
        self.closed = False
        self.close_error = None
        self.memory_fault = None
        self.unconfirmed_events = []

    def __getattr__(self, name):
        return getattr(self.session, name)

    @property
    def infrastructure_failure(self):
        return self.memory_fault or getattr(self.session, "infrastructure_failure", None)

    @property
    def over(self):
        return bool(self.memory_fault or self.session.over)

    def _require_healthy_memory(self):
        if self.memory_fault:
            raise Stop("Public episode evidence could not be archived; no further robot calls will run")

    def _archive_failed(self, error, operation):
        if self.memory_fault is None:
            self.memory_fault = {"code": "infrastructure_memory_archive", "operation": operation,
                                 "type": type(error).__name__, "message": str(error),
                                 "unconfirmed_events": len(self.unconfirmed_events)}
        self._require_healthy_memory()

    def _flush_events(self):
        while self.unconfirmed_events:
            kind, payload = self.unconfirmed_events[0]
            try:
                self.memory.record(kind, payload)
            except Exception as error:
                self._archive_failed(error, "record_" + kind)
            # A native ACK remains native evidence even when memory fails. Do
            # not report the event as remembered until record() acknowledges it.
            self.unconfirmed_events.pop(0)

    def record_public_event(self, kind, payload):
        self._require_healthy_memory()
        self.unconfirmed_events.append((kind, payload))
        self._flush_events()

    def open(self, settings, rec, attach):
        self.attach = attach
        self.session.open(settings, rec, attach)
        try:
            self.memory = MemoryService(rec.dir / "memory", self.episode_id)
        except Exception as error:
            self._archive_failed(error, "open_memory")
        if getattr(settings, "decision_state", False):
            from nativerua.core.memory.decision import DecisionState
            self.decision = DecisionState(self.memory, self.session.public_state)
        self._drain()
        state = self.session.public_state()
        if state:
            self.record_public_event("state", state)
        snapshot = self.session.public_snapshot()
        if snapshot:
            self.record_public_event("observation", snapshot)

    def _drain(self):
        self._require_healthy_memory()
        try:
            self.unconfirmed_events.extend(self.session.drain_public_events())
        except Exception as error:
            self._archive_failed(error, "drain_public_events")
        self._flush_events()

    def dispatch(self, name, args, kwargs):
        self._require_healthy_memory()
        if name == "public_sdk_descriptor":
            if args or kwargs:
                raise TypeError("public_sdk_descriptor takes no arguments")
            describe = getattr(self.session, "public_sdk_descriptor", None)
            if not callable(describe):
                raise ValueError("This session does not declare a public SDK contract")
            descriptor = describe()
            if not isinstance(descriptor, dict):
                raise ValueError("The public SDK contract must be a dictionary")
            _public(descriptor)
            return deepcopy(descriptor)
        if name.startswith("memory."):
            method = name.partition(".")[2]
            try:
                if method == "look":
                    return self._look(*args, **kwargs)
                if method in {"current", "remember", "intend", "question"}:
                    if self.decision is None:
                        raise ValueError("Enable harness.decision_state for decision APIs")
                    return getattr(self.decision, method)(*args, **kwargs)
                return self.memory.dispatch(method, args, kwargs)
            except (OSError, sqlite3.Error) as error:
                self._archive_failed(error, "memory." + method)
            except ValueError as error:
                # Bad query/note arguments are correctable policy errors. A
                # verified archive whose image bytes changed is an evidence fault.
                if str(error).startswith("Stored observation artifact changed:"):
                    self._archive_failed(error, "memory." + method)
                raise
        before = None
        state = None
        result = None
        cache_key = None
        if self.decision is not None:
            import json
            from nativerua.core.memory.decision import clock
            from nativerua.core.runtime.kernel import CallFailed
            self._cell_calls += 1
            if self._cell_calls > 256:
                raise CallFailed("NotExecuted", "Cell SDK budget exhausted (256 calls); use local vectorized geometry, then reconsider the question. Earlier actions are not replayed.")
            self.decision.check(name, args, kwargs)
            state = self.session.public_state()
            before = clock(state)
            self.decision._before_action_seq = self.memory.db.execute("SELECT max(seq) FROM events").fetchone()[0]
            if name == "camera" and before is not None:
                snapshot = self.session.public_snapshot() or {}
                cache_key = json.dumps([state, snapshot.get("snapshot_id"), args, kwargs], sort_keys=True)
                if cache_key in self.decision.camera_cache:
                    return deepcopy(self.decision.camera_cache[cache_key])
        error = None
        try:
            result = self.session.dispatch(name, args, kwargs)
        except BaseException as exc:
            error = exc
            raise
        finally:
            # Drain every SDK call, including partial execution, before the next
            # statement in the same cell. Never retry an ambiguous action.
            self._drain()
            if self.decision is not None and not kwargs.get("dry_run", False):
                try:
                    self.decision.executed(name, before, error, args=args, kwargs=kwargs, before_state=state, result=result)
                except (OSError, sqlite3.Error) as archive_error:
                    self._archive_failed(archive_error, "decision_execution")
        if cache_key is not None:
            if len(self.decision.camera_cache) >= 8:
                self.decision.camera_cache.clear()
            self.decision.camera_cache[cache_key] = deepcopy(result)
        if name in {"find", "measure"} and getattr(self.session, "perception", False):
            self._remember_perception(name, result)
        return result

    def _remember_perception(self, method, result):
        """Allowlisted public return values, joined to their actual public pixels.

        Both upstream scenes return the same Thing/Mask dataclasses; dict values
        are also accepted. Registered Views are public RGB inputs to perception,
        never simulator objects. An older/mixed view cannot become a fresh belief.
        """
        from PIL import Image
        import numpy as np

        def field(value, key, default=None):
            return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)

        def number(value):
            value = float(value)
            if not math.isfinite(value):
                raise ValueError("nonfinite public estimate")
            return value

        def vector(value, length):
            if len(value) != length:
                raise ValueError("invalid public estimate shape")
            return [number(item) for item in value]

        snapshot = self.session.public_snapshot()
        state = self.session.public_state()
        if (not snapshot or not state or snapshot.get("episode_id") != self.episode_id
                or snapshot.get("state_version") != state.get("state_version")):
            return
        if snapshot.get("sim_time_s") != state.get("sim_time_s"):
            return
        physics = state.get("counters", {}).get("physics_substeps")
        if physics is not None and snapshot.get("physics_frame") != physics:
            return
        # This also rechecks the archived image hashes. Evidence faults use the
        # existing latch; malformed or unavailable perception is not a positive.
        try:
            snapshot = self.memory.read_observation(snapshot["snapshot_id"])
        except ValueError as error:
            if str(error).startswith("Stored observation artifact changed:"):
                self._archive_failed(error, "perception_observation")
            return
        host = getattr(self.session, "host", None)
        scene = getattr(host, "scene", None)
        registered = getattr(scene, "masks", {})
        estimates = []
        items = list(result) if method == "find" and isinstance(result, (list, tuple)) else [result]
        for item in items:
            if method == "measure" and (field(item, "found") is not True or field(item, "step") != self.session.step):
                continue
            try:
                masks = [item] if method == "find" else list(field(item, "masks", {}).values())
                if not masks:
                    continue
                cameras, outlines = [], []
                for mask in masks:
                    identity, camera = field(mask, "id"), field(mask, "cam")
                    _, view = registered[identity]
                    view_seq = getattr(view, "seq", getattr(view, "step", None))
                    current_seq = getattr(getattr(host, "snap", None), "seq", self.session.step)
                    if view_seq != current_seq or field(mask, "seq") != view_seq:
                        raise ValueError("historical public outline")
                    frame = snapshot["frames"][camera]
                    with Image.open(frame["rgb_path"]) as image:
                        rgb = np.asarray(image.convert("RGB"))
                    pixels = np.asarray(field(mask, "pixels"))
                    if (getattr(view, "cam", None) != camera or not np.array_equal(rgb, view.image)
                            or pixels.dtype != bool or pixels.shape != rgb.shape[:2]
                            or not pixels.any() or int(pixels.sum()) != field(mask, "area")):
                        raise ValueError("public outline does not match archived RGB")
                    confidence = number(field(mask, "score"))
                    if not 0 <= confidence <= 1:
                        raise ValueError("invalid segmentation confidence")
                    cameras.append(camera)
                    outlines.append({"camera_id": camera, "mask_id": int(identity),
                        "confidence": confidence, "area_px": int(pixels.sum()),
                        "box_px": vector(field(mask, "box"), 4), "centroid_px": vector(field(mask, "centroid"), 2)})
                label = field(item, "label", "")
                estimate = {"kind": "segmentation_2d" if method == "find" else "object_geometry",
                    "label": label[:240] if isinstance(label, str) else "", "found": True,
                    "geometry_available": method == "measure", "outlines": outlines}
                if method == "measure":
                    estimate.update(center_m=vector(field(item, "center_xyz"), 3),
                                    size_m=vector(field(item, "size"), 3), top_m=number(field(item, "top")))
                    if min(estimate["size_m"]) < 0:
                        raise ValueError("negative public size")
                    error_mm = field(item, "err_mm")
                    warning = field(item, "warning")
                    estimate["uncertainty"] = {"position_error_m": None if error_mm is None else number(error_mm)/1000,
                        "warning": warning[:2000] if isinstance(warning, str) else "",
                        "notes": [text[:1000] for text in field(item, "notes", []) if isinstance(text, str)][:8]}
                    if estimate["uncertainty"]["position_error_m"] is not None and estimate["uncertainty"]["position_error_m"] < 0:
                        raise ValueError("negative public uncertainty")
                    for source, target in (("grip_yaw", "grasp_yaw_deg"), ("on_z", "support_z_m")):
                        estimate[target] = None if field(item, source) is None else number(field(item, source))
                    estimate["round"] = field(item, "round") is True
                estimate["source"] = {"kind": "public_robot_result", "method": method,
                    "snapshot_id": snapshot["snapshot_id"], "camera_ids": sorted(set(cameras)),
                    "state_version": snapshot["state_version"], "physics_frame": snapshot.get("physics_frame"),
                    "coordinate_frame": state.get("coordinate_frame", state.get("pose_frame"))}
                identity = field(item, "id")
                if type(identity) is not int or identity <= 0:
                    continue
                kind = "mask:" + cameras[0] if method == "find" else "thing"
                estimates.append({"entity_id": f"{self.episode_id}:{kind}:{identity}", "estimate": estimate})
            except (KeyError, TypeError, ValueError, AttributeError):
                continue
            except OSError as error:
                self._archive_failed(error, "perception_pixels")
        if estimates:
            payload = {"snapshot_id": snapshot["snapshot_id"],
                "state_version": snapshot["state_version"], "entities": estimates}
            self.record_public_event("perception", payload)
            if self.decision is not None:
                ref = self.memory.events(kind="perception", limit=1)[0]["event_id"]
                self.decision.ingest_perception(payload, ref)

    def _look(self, snapshot_id, camera_id=None):
        from PIL import Image
        import numpy as np
        snapshot = self.memory.read_observation(snapshot_id)
        cameras = [camera_id] if camera_id is not None else list(snapshot["frames"])
        for camera in cameras:
            frame = snapshot["frames"][camera]
            self.attach("memory_" + camera, np.asarray(Image.open(frame["rgb_path"]).convert("RGB")),
                        f"Historical evidence {snapshot_id}, {camera}, sim time {snapshot.get('sim_time_s')}; not current")
        return {"snapshot_id": snapshot_id, "camera_ids": cameras, "historical": True}

    def conclude(self, timeout_s):
        if self.memory_fault:
            return {"success": None, "progress": None, "ungraded": True,
                    "reason": "infrastructure_memory_archive", "step": self.session.step,
                    "step_limit": self.session.step_limit}
        return self.session.conclude(timeout_s)

    def conclude_ungraded(self, timeout_s):
        conclude = getattr(self.session, "conclude_ungraded", None)
        if self.memory_fault or conclude is None:
            return self.conclude(timeout_s)
        return conclude(timeout_s)

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.session.close()
        except Exception as error:
            self.close_error = {"type": type(error).__name__, "message": str(error)}
            raise
        finally:
            if self.memory is not None:
                try:
                    self.memory.close()
                except Exception as error:
                    if self.close_error is None:
                        self.close_error = {"type": type(error).__name__, "message": str(error)}
                    raise
