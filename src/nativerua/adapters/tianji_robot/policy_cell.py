"""Native-RUA persistent Python sandbox and Zero-Hardcode capability guard (Appendix C.1 & Table 8).

Alignment with Native-RUA:
  1. Static AST guard enforces <= 4.5 KB single-turn cell cap (Table 8 Tier-D), blocks filesystem/network/
     dunder escapes, pre-imports `np`, `math`, `json`, and optional `cv2` (Appendix C.1), and statically
     rejects literal 3D world poses passed directly to motion calls (Eq. 2 / Table 8 Tier-D).
  2. Dynamic capability gate (`CommandGate`) enforces that `move()` ONLY accepts a host-signed,
     fresh, quality-verified `PointEstimate` + bounded object-relative offset (Eq. 2), with support
     for `dry_run` reachability pre-checks (Appendix C.2) and `contact_expected` guarded probing (D.3).
  3. Bounded line-execution trace (`max_steps`) guards against infinite loops while preserving prior
     sandbox variables intact across turns.
  4. ZERO external segmentation / detection / depth primitives in the sandbox namespace.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import io
import json
import math
import sys
from typing import Any

import numpy as np

try:
    import cv2 as _cv2_mod  # type: ignore[import-untyped]
except Exception:  # pragma: no cover - cv2 optional on minimal CPU envs
    _cv2_mod = None

from .schema import CommandReceipt, PixelSighting, PointEstimate, ReceiptStatus, SceneRef, SupportPlane

MAX_CELL_BYTES = 4500  # Matches Native-RUA Table 8 Tier-D rejection threshold (> 4.5 KB)
MAX_AST_NODES = 1400
MAX_STDOUT_CHARS = 4096
MAX_EXEC_STEPS = 4000

_FORBIDDEN_NAMES = frozenset(
    {
        "open",
        "eval",
        "exec",
        "compile",
        "__import__",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "input",
        "breakpoint",
        "memoryview",
        "object",
    }
)

_ALLOWED_SAFE_IMPORTS = frozenset({"math", "numpy", "json", "cv2"})


def _safe_type(obj: Any) -> Any:
    """Single-argument read-only `type(obj)` (blocks 3-arg dynamic class creation)."""
    return type(obj)


def _safe_hasattr(obj: Any, name: str) -> bool:
    if not isinstance(name, str) or name.startswith("_"):
        return False
    return hasattr(obj, name)


_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "float": float,
    "hasattr": _safe_hasattr,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "print": print,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "type": _safe_type,
    "zip": zip,
    "True": True,
    "False": False,
    "None": None,
}

_MOTION_FUNCS = frozenset({"move", "move_path", "goto", "move_to"})


class PolicyCellError(RuntimeError):
    """Raised when a policy cell violates structural Zero-Hardcode or sandbox rules."""


def _is_numeric_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_numeric_literal(node.operand)
    return False


def _is_literal_xyz(node: ast.AST) -> bool:
    """Detect literal 3-element numeric tuple/list/np.array([...]) world coordinates."""
    if isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) == 3:
        return all(_is_numeric_literal(e) for e in node.elts)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "array":
        if node.args and _is_literal_xyz(node.args[0]):
            return True
    return False


def validate_cell_ast(source: str, *, max_bytes: int = MAX_CELL_BYTES, max_nodes: int = MAX_AST_NODES) -> ast.Module:
    """Task-agnostic structural Zero-Hardcode & safety AST verifier."""
    raw = source.encode("utf-8")
    if len(raw) > max_bytes:
        raise PolicyCellError(f"cell_too_large:{len(raw)}B>{max_bytes}B")
    if not source.strip():
        raise PolicyCellError("empty_cell")
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as exc:
        raise PolicyCellError(f"syntax_error:line_{exc.lineno}:{exc.msg}") from exc

    literal_xyz_vars: set[str] = set()
    node_count = 0

    for node in ast.walk(tree):
        node_count += 1
        if node_count > max_nodes:
            raise PolicyCellError(f"ast_too_complex:{node_count}>{max_nodes}")

        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in _ALLOWED_SAFE_IMPORTS:
                    raise PolicyCellError(f"forbidden_import_statement:{alias.name}")
        if isinstance(node, ast.ImportFrom):
            if (node.module or "") not in _ALLOWED_SAFE_IMPORTS:
                raise PolicyCellError(f"forbidden_import_statement:{node.module}")
        if isinstance(node, ast.Name) and node.id == "STROKES" and not isinstance(node.ctx, ast.Load):
            raise PolicyCellError("forbidden_rebind:STROKES")
        if isinstance(node, ast.Name) and (node.id in _FORBIDDEN_NAMES or node.id.startswith("__")):
            raise PolicyCellError(f"forbidden_identifier:{node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise PolicyCellError(f"forbidden_private_attribute:{node.attr}")
        if isinstance(node, ast.Assign):
            if _is_literal_xyz(node.value):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        literal_xyz_vars.add(tgt.id)
        if isinstance(node, ast.Call):
            fname = ""
            if isinstance(node.func, ast.Name):
                fname = node.func.id
            elif isinstance(node.func, ast.Attribute):
                fname = node.func.attr
            if fname in _MOTION_FUNCS:
                target_arg: ast.AST | None = node.args[1] if len(node.args) >= 2 else None
                for kw in node.keywords:
                    if kw.arg == "target":
                        target_arg = kw.value
                if target_arg is not None:
                    if _is_literal_xyz(target_arg):
                        raise PolicyCellError("zero_hardcode_violation:literal_world_xyz_in_motion_call")
                    if isinstance(target_arg, ast.Name) and target_arg.id in literal_xyz_vars:
                        raise PolicyCellError(
                            f"zero_hardcode_violation:const_propagated_world_xyz:{target_arg.id}"
                        )
    return tree


@dataclass
class CellResult:
    ok: bool
    stdout: str
    error: str
    recoverable: bool
    had_side_effect: bool
    hold_active: bool
    finished: bool
    finish_payload: dict[str, Any] | None
    captured_scene: SceneRef | None
    receipts: list[dict[str, Any]]
    visual_attachments: dict[str, bytes] | None = None
    failed_geometry: list[dict[str, Any]] | None = None

    def to_receipt_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "ok": self.ok,
            "stdout": self.stdout,
            "hold_active": self.hold_active,
            "finished": self.finished,
        }
        if self.error:
            out["error"] = self.error
            out["recoverable"] = self.recoverable
        if self.failed_geometry:
            out["failed_geometry"] = self.failed_geometry
        if self.receipts:
            out["receipts"] = self.receipts
        if self.captured_scene is not None:
            out["scene"] = self.captured_scene.summary()
        if self.finish_payload is not None:
            out["finish"] = self.finish_payload
        return out


class PolicySession:
    """Persistent capability-sandboxed REPL session bound to Native-RUA pure-RGB host runtime."""

    def __init__(self, host_api: Any, *, max_steps: int = MAX_EXEC_STEPS) -> None:
        self.host_api = host_api
        self.max_steps = int(max_steps)
        self._finished = False
        self._finish_payload: dict[str, Any] | None = None
        self._turn_receipts: list[CommandReceipt] = []
        self._turn_captured: SceneRef | None = None
        self._turn_side_effect = False
        self.grounding_log: list[dict[str, Any]] = []
        self._stdout = io.StringIO()

        def _capture(*, cameras: tuple[str, ...] | None = None) -> SceneRef:
            sc = self.host_api.capture(cameras=cameras)
            self._turn_captured = sc
            return sc

        def _resolve_scene(first_arg: Any) -> tuple[SceneRef, bool]:
            if isinstance(first_arg, SceneRef):
                return first_arg, True
            latest = self.host_api.latest_scene
            if latest is None:
                raise RuntimeError("no_active_scene:call_capture_first")
            return latest, False

        def _coerce_uv(val: Any) -> tuple[float, float]:
            if isinstance(val, dict):
                if "refined_uv" in val:
                    val = val["refined_uv"]
                elif "uv" in val:
                    val = val["uv"]
            return (float(val[0]), float(val[1]))

        def _image(scene_or_cam: Any, camera: str | None = None) -> np.ndarray:
            sc, had_sc = _resolve_scene(scene_or_cam)
            cam = camera if had_sc else scene_or_cam
            if not isinstance(cam, str):
                raise TypeError("image() requires a camera name string")
            return self.host_api.image(sc, cam)

        def _coerce_sightings(sightings: Any) -> tuple[PixelSighting, ...]:
            out: list[PixelSighting] = []
            for item in sightings:
                if isinstance(item, PixelSighting):
                    out.append(item)
                elif isinstance(item, (tuple, list)) and len(item) == 2 and isinstance(item[1], (tuple, list, dict)):
                    u_val, v_val = _coerce_uv(item[1])
                    out.append(
                        PixelSighting(
                            camera_id=str(item[0]),
                            uv=(u_val, v_val),
                            landmark_tag="landmark",
                        )
                    )
                elif isinstance(item, (tuple, list)) and len(item) >= 3:
                    label = str(item[3]) if len(item) >= 4 else "landmark"
                    out.append(
                        PixelSighting(
                            camera_id=str(item[0]),
                            uv=(float(item[1]), float(item[2])),
                            landmark_tag=label,
                        )
                    )
                elif isinstance(item, dict):
                    cam = str(item.get("camera_id") or item.get("camera") or item.get("cam"))
                    if "uv" in item or "refined_uv" in item:
                        u_val, v_val = _coerce_uv(item)
                    else:
                        u_val, v_val = float(item["u"]), float(item["v"])
                    out.append(
                        PixelSighting(
                            camera_id=cam,
                            uv=(u_val, v_val),
                            landmark_tag=str(item.get("landmark_tag") or item.get("landmark") or "landmark"),
                        )
                    )
                else:
                    raise TypeError(f"Unsupported sighting element: {type(item).__name__}")
            return tuple(out)

        def _triangulate(
            scene_or_sightings: Any,
            sightings: Any = None,
            *,
            min_parallax_deg: float = 1.0,
            max_residual_px: float = 3.0,
        ) -> PointEstimate:
            sc, had_sc = _resolve_scene(scene_or_sightings)
            s_arg = sightings if had_sc else scene_or_sightings
            pixels = _coerce_sightings(s_arg)
            estimate = self.host_api.triangulate(
                sc,
                pixels,
                min_parallax_deg=min_parallax_deg,
                max_residual_px=max_residual_px,
            )
            self.grounding_log.append({
                "method": "triangulate", "scene": sc.scene_id, "frames": sc.frame_hashes,
                "pixels": [[p.camera_id, *p.uv] for p in pixels],
                "estimate": estimate.summary(),
            })
            return estimate

        def _fit_plane(scene_or_ests: Any, estimates: Any = None) -> SupportPlane:
            sc, had_sc = _resolve_scene(scene_or_ests)
            e_arg = estimates if had_sc else scene_or_ests
            return self.host_api.fit_plane(sc, tuple(e_arg))

        def _plane_point(
            scene_or_cam: Any,
            arg2: Any,
            arg3: Any = None,
            arg4: Any = None,
        ) -> PointEstimate:
            sc, had_sc = _resolve_scene(scene_or_cam)
            if had_sc:
                camera, uv, plane_or_z = arg2, arg3, arg4
            else:
                camera, uv, plane_or_z = scene_or_cam, arg2, arg3
            anchored = isinstance(plane_or_z, (PointEstimate, SupportPlane))
            if isinstance(plane_or_z, PointEstimate):
                if not plane_or_z.quality_ok or plane_or_z.xyz_m is None:
                    raise RuntimeError(f"invalid_plane_reference_estimate:{plane_or_z.reject_reason}")
                plane_or_z = float(plane_or_z.xyz_m[2])
            elif not isinstance(plane_or_z, (SupportPlane, int, float, np.floating, np.integer)):
                raise TypeError(
                    "plane_point 4th arg `plane_or_z` must be a SupportPlane, a host-signed PointEstimate, "
                    f"or a scalar z_m float (got {type(plane_or_z).__name__})"
                )
            uv = _coerce_uv(uv)
            estimate = self.host_api.plane_point(sc, str(camera), uv, plane_or_z)
            self.grounding_log.append({
                "method": "plane_point", "scene": sc.scene_id, "frames": sc.frame_hashes,
                "pixels": [[str(camera), *uv]], "anchored": anchored, "estimate": estimate.summary(),
            })
            return estimate

        def _refine_local_moment(
            scene_or_cam: Any,
            arg2: Any,
            arg3: Any = None,
            *,
            radius_px: int = 24,
        ) -> dict[str, Any]:
            sc, had_sc = _resolve_scene(scene_or_cam)
            if had_sc:
                camera, seed_uv = arg2, arg3
            else:
                camera, seed_uv = scene_or_cam, arg2
            return self.host_api.refine_local_moment(sc, str(camera), _coerce_uv(seed_uv), radius_px=int(radius_px))

        def _crop_zoom(
            scene_or_cam: Any,
            arg2: Any = None,
            arg3: Any = None,
            *,
            box_xyxy: Any = None,
            center_uv: Any = None,
            radius_px: int = 80,
        ) -> dict[str, Any]:
            sc, had_sc = _resolve_scene(scene_or_cam)
            if had_sc:
                camera, region_or_uv = arg2, arg3
            else:
                camera, region_or_uv = scene_or_cam, arg2
            if region_or_uv is not None and box_xyxy is None and center_uv is None:
                if isinstance(region_or_uv, dict):
                    center_uv = _coerce_uv(region_or_uv)
                elif isinstance(region_or_uv, (tuple, list)) and len(region_or_uv) == 2:
                    center_uv = region_or_uv
                elif isinstance(region_or_uv, (tuple, list)) and len(region_or_uv) == 4:
                    box_xyxy = region_or_uv
                else:
                    raise TypeError("crop_zoom target must be center_uv=(u,v) or box_xyxy=(x0,y0,x1,y1)")
            return self.host_api.crop_zoom(
                sc,
                str(camera),
                box_xyxy=box_xyxy,
                center_uv=center_uv,
                radius_px=int(radius_px),
            )

        def _epipolar_guide(
            scene_or_cam: Any,
            arg2: Any,
            arg3: Any = None,
            arg4: Any = None,
            *,
            dst_cameras: Any = None,
            zoom_crop: bool = True,
        ) -> dict[str, Any]:
            sc, had_sc = _resolve_scene(scene_or_cam)
            if had_sc:
                src_camera, src_uv = arg2, arg3
                if arg4 is not None and dst_cameras is None:
                    dst_cameras = arg4
            else:
                src_camera, src_uv = scene_or_cam, arg2
                if arg3 is not None and dst_cameras is None:
                    dst_cameras = arg3
            if isinstance(dst_cameras, str):
                dst_cameras = (dst_cameras,)
            return self.host_api.epipolar_guide(
                sc,
                str(src_camera),
                _coerce_uv(src_uv),
                dst_cameras=dst_cameras,
                zoom_crop=bool(zoom_crop),
            )

        def _project_check(
            scene_or_est: Any,
            arg2: Any = None,
            arg3: Any = None,
            *,
            cameras: Any = None,
            label: str = "",
        ) -> dict[str, Any]:
            sc, had_sc = _resolve_scene(scene_or_est)
            if had_sc:
                estimate = arg2
                if arg3 is not None and cameras is None:
                    cameras = arg3
            else:
                estimate = scene_or_est
                if arg2 is not None and cameras is None:
                    cameras = arg2
            if isinstance(cameras, str):
                cameras = (cameras,)
            return self.host_api.project_check(sc, estimate, cameras=cameras, label=label)

        def _move(
            arm: str,
            target: PointEstimate,
            *,
            offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
            rpy_deg: tuple[float, float, float] | None = None,
            path: str = "line",
            command_id: str | None = None,
            speed: float = 0.5,
            max_delta_torque_nm: float = 5.0,
            dry_run: bool = False,
            contact_expected: bool = False,
        ) -> CommandReceipt:
            if not isinstance(target, PointEstimate):
                raise PolicyCellError(
                    "zero_hardcode_violation:move_requires_host_signed_PointEstimate"
                    ". Pass a signed estimate for an object-relative goal. For displacement from "
                    "the measured TCP, call move_relative(arm, delta). Set dry_run=True for a reachability check. "
                    "Read the returned receipt via r.status.value, r.reason and r.telemetry (dict)."
                )
            rec = self.host_api.move(
                arm=arm,
                target=target,
                offset=offset,
                rpy_deg=rpy_deg,
                path=path,
                command_id=command_id,
                speed=speed,
                max_delta_torque_nm=max_delta_torque_nm,
                dry_run=bool(dry_run),
                contact_expected=bool(contact_expected),
            )
            self._turn_receipts.append(rec)
            if not dry_run and not (rec.telemetry or {}).get("queued") and rec.status != ReceiptStatus.REJECTED:
                self._turn_side_effect = True
            return rec

        def _move_path(
            arm: str,
            target: PointEstimate,
            offsets: Any,
            *,
            rpy_deg: tuple[float, float, float] | None = None,
            path: str = "line",
            command_id: str | None = None,
            speed: float = 0.5,
            max_delta_torque_nm: float = 5.0,
            dry_run: bool = False,
            contact_expected: bool = False,
        ) -> CommandReceipt:
            if not isinstance(target, PointEstimate):
                raise PolicyCellError(
                    "zero_hardcode_violation:move_path_requires_host_signed_PointEstimate"
                    "(pass the PointEstimate object 'est' directly, not est.xyz_m or a list)"
                )
            rec = self.host_api.move_path(
                arm=arm,
                target=target,
                offsets=offsets,
                rpy_deg=rpy_deg,
                path=path,
                command_id=command_id,
                speed=speed,
                max_delta_torque_nm=max_delta_torque_nm,
                dry_run=bool(dry_run),
                contact_expected=bool(contact_expected),
            )
            self._turn_receipts.append(rec)
            if not dry_run and not (rec.telemetry or {}).get("queued") and rec.status != ReceiptStatus.REJECTED:
                self._turn_side_effect = True
            return rec

        def _move_relative(
            arm: str,
            delta: tuple[float, float, float],
            *,
            rpy_deg: tuple[float, float, float] | None = None,
            path: str = "line",
            command_id: str | None = None,
            speed: float = 0.5,
            max_delta_torque_nm: float = 5.0,
            dry_run: bool = False,
            contact_expected: bool = False,
        ) -> CommandReceipt:
            rec = self.host_api.move_relative(
                arm=arm,
                delta=delta,
                rpy_deg=rpy_deg,
                path=path,
                command_id=command_id,
                speed=speed,
                max_delta_torque_nm=max_delta_torque_nm,
                dry_run=bool(dry_run),
                contact_expected=bool(contact_expected),
            )
            self._turn_receipts.append(rec)
            if not dry_run and not (rec.telemetry or {}).get("queued") and rec.status != ReceiptStatus.REJECTED:
                self._turn_side_effect = True
            return rec

        def _grip(arm: str, opening: float | str, *, command_id: str | None = None) -> CommandReceipt:
            rec = self.host_api.grip(arm=arm, opening=opening, command_id=command_id)
            self._turn_receipts.append(rec)
            if not (rec.telemetry or {}).get("queued") and rec.status != ReceiptStatus.REJECTED:
                self._turn_side_effect = True
            return rec

        def _home(arm: str = "both", *, command_id: str | None = None) -> list[CommandReceipt]:
            recs = self.host_api.home(arm=arm, command_id=command_id)
            for rec in recs:
                self._turn_receipts.append(rec)
                if not (rec.telemetry or {}).get("queued") and rec.status != ReceiptStatus.REJECTED:
                    self._turn_side_effect = True
            return recs

        def _state() -> dict[str, Any]:
            return self.host_api.public_state()

        def _finish(status: str = "done", summary: str = "") -> dict[str, Any]:
            self._finished = True
            self._finish_payload = {"status": str(status), "summary": str(summary)}
            return dict(self._finish_payload)

        def _safe_import(name: str, globals_: Any = None, locals_: Any = None, fromlist: Any = (), level: int = 0) -> Any:
            if name == "math":
                return math
            if name == "numpy":
                return np
            if name == "json":
                return json
            if name == "cv2" and _cv2_mod is not None:
                return _cv2_mod
            raise PolicyCellError(f"forbidden_import_statement:{name}")

        builtins_ns = dict(_SAFE_BUILTINS)
        builtins_ns["__import__"] = _safe_import
        def _print(*objects, sep=" ", end="\n", file=None, flush=False):
            print(*objects, sep=sep, end=end, file=self._stdout if file is None else file, flush=flush)

        builtins_ns["print"] = _print

        self.namespace: dict[str, Any] = {
            "__builtins__": builtins_ns,
            "json": json,
            "math": math,
            "np": np,
            "PixelSighting": PixelSighting,
            "capture": _capture,
            "image": _image,
            "crop_zoom": _crop_zoom,
            "epipolar_guide": _epipolar_guide,
            "project_check": _project_check,
            "refine_local_moment": _refine_local_moment,
            "triangulate": _triangulate,
            "fit_plane": _fit_plane,
            "plane_point": _plane_point,
            "move": _move,
            "move_path": _move_path,
            "move_relative": _move_relative,
            "grip": _grip,
            "home": _home,
            "state": _state,
            "finish": _finish,
        }
        if _cv2_mod is not None:
            self.namespace["cv2"] = _cv2_mod
        self._sync_task_artifacts()

    def _sync_task_artifacts(self) -> None:
        if hasattr(self.host_api, "task_artifacts"):
            arts = self.host_api.task_artifacts()
            if "STROKES" in arts:
                self.namespace["STROKES"] = arts["STROKES"]

    def observation_after_cell(self, result: CellResult) -> SceneRef | None:
        scene = result.captured_scene
        retry = any(r.get("telemetry", {}).get("gateway_status") == "retry" for r in result.receipts)
        if ((result.had_side_effect or retry) and not result.finished and not result.hold_active
                and not getattr(self.host_api.backend, "done", False)
                and (scene is None or scene.state_version != self.host_api.gate.state_version)):
            scene = self.host_api.capture()
        if scene is not None:
            self.namespace["scene"] = scene
        return scene

    def run_cell(self, source: str) -> CellResult:
        """Validate and execute one concise policy cell in the persistent namespace."""
        self._turn_receipts = []
        self._turn_captured = None
        self._turn_side_effect = False
        self.grounding_log = []
        self._sync_task_artifacts()

        try:
            tree = validate_cell_ast(source)
            code_obj = compile(tree, "<policy_cell>", "exec")
        except (PolicyCellError, SyntaxError) as exc:
            error = f"syntax_error:line_{exc.lineno}:{exc.msg}" if isinstance(exc, SyntaxError) else str(exc)
            return CellResult(
                ok=False,
                stdout="",
                error=error,
                recoverable=True,
                had_side_effect=False,
                hold_active=bool(self.host_api.gate.hold_active),
                finished=False,
                finish_payload=None,
                captured_scene=None,
                receipts=[],
            )

        buf = self._stdout = io.StringIO()
        step_counter = [0]
        max_steps = self.max_steps

        def _trace(frame: Any, event: str, arg: Any) -> Any:
            if event == "line" and frame.f_code.co_filename == "<policy_cell>":
                step_counter[0] += 1
                if step_counter[0] > max_steps:
                    raise PolicyCellError(f"execution_step_limit_exceeded:{max_steps}")
            return _trace

        err_msg = ""
        ok = True
        prev_trace = sys.gettrace()
        if hasattr(self.host_api, "begin_turn"):
            self.host_api.begin_turn()
        try:
            sys.settrace(_trace)
            exec(code_obj, self.namespace, self.namespace)
        except Exception as exc:
            ok = False
            err_msg = f"{type(exc).__name__}:{exc}"
        finally:
            sys.settrace(prev_trace)

        if ok and hasattr(self.host_api, "flush_turn"):
            batch_rec = self.host_api.flush_turn()
            if batch_rec is not None:
                self._turn_receipts.append(batch_rec)
                if (batch_rec.status != ReceiptStatus.REJECTED
                        or batch_rec.state_version_after != batch_rec.state_version_before):
                    self._turn_side_effect = True
        elif not ok and hasattr(self.host_api, "backend") and hasattr(self.host_api.backend, "discard_turn"):
            self.host_api.backend.discard_turn()

        self._sync_task_artifacts()

        out = buf.getvalue()
        if len(out) > MAX_STDOUT_CHARS:
            out = out[:MAX_STDOUT_CHARS] + "\n...[stdout truncated]"

        hold_active = bool(self.host_api.gate.hold_active)
        non_dry_receipts = [r for r in self._turn_receipts if not r.dry_run]
        any_rejected = any(r.status == ReceiptStatus.REJECTED for r in non_dry_receipts)
        any_fatal_stop = any(
            r.status in (ReceiptStatus.PROTECTIVE_STOP, ReceiptStatus.OUTCOME_UNKNOWN)
            for r in non_dry_receipts
        )
        recoverable = (not ok or any_rejected) and (not any_fatal_stop) and (not hold_active)
        if any_fatal_stop:
            ok = False
            if not err_msg:
                err_msg = f"motion_hold_latched:{self.host_api.gate.hold_reason}"
        elif any_rejected and ok:
            ok = False
            rej = [r.reason for r in non_dry_receipts if r.status == ReceiptStatus.REJECTED]
            err_msg = f"command_rejected:{';'.join(rej)}"

        failed_geometry: list[dict[str, Any]] = []
        if not ok:
            for entry in reversed(self.grounding_log):
                est = entry["estimate"]
                if est["quality_ok"]:
                    continue
                failed_geometry.append(
                    {
                        "method": entry.get("method"),
                        "pixels": entry.get("pixels"),
                        "support_views": est.get("support_views"),
                        "residual_px": est.get("residual_px"),
                        "skew_gap_mm": est.get("skew_gap_mm"),
                        "reject_reason": est.get("reject_reason"),
                    }
                )
                if len(failed_geometry) == 3:
                    break
            failed_geometry.reverse()
        if failed_geometry and err_msg == "AssertionError:":
            detail_parts = []
            for fg in failed_geometry[:3]:
                detail_parts.append(
                    f"{fg.get('method')}({fg.get('pixels')}): {fg.get('reject_reason')}"
                )
            err_msg = (
                f"{err_msg} [failed_geometry: {'; '.join(detail_parts)}; "
                "inspect both views with crop_zoom/epipolar_guide or switch to a camera pair where the target is visible]"
            )

        vis_att = (
            self.host_api.consume_visual_attachments()
            if hasattr(self.host_api, "consume_visual_attachments")
            else {}
        )
        return CellResult(
            ok=ok,
            stdout=out,
            error=err_msg,
            recoverable=recoverable,
            had_side_effect=self._turn_side_effect,
            hold_active=hold_active,
            finished=self._finished,
            finish_payload=self._finish_payload,
            captured_scene=self._turn_captured,
            receipts=[r.to_dict() for r in self._turn_receipts],
            visual_attachments=vis_att or None,
            failed_geometry=failed_geometry or None,
        )
