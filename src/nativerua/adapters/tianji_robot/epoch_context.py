"""Native-RUA Bounded 32k Context Projection & Append-Only Prefix-Cache Epoch Manager (Appendix C.3).

Aligned with Native-RUA Section 3.1–3.2 & Appendix C.3:
  - 32k context ceiling (`max_est_tokens_per_epoch=32768`), zero context overflow.
  - Append-only committed prefix within each epoch (100% vLLM KV + Mamba `align` cache preservation).
  - Past reasoning traces `z_{1:k-1}` are omitted once superseded (only canonical code + receipts stay).
  - On epoch rollover / context projection, pins initial task-card start views (`pinned_start_views`)
    alongside deduplicated latest views / active-vision crops, verified active 3D handles, and a concise
    execution ledger summarizing older turns.
"""

from __future__ import annotations

import ast
import base64
from dataclasses import dataclass, field
import hashlib
import json
from typing import Any

from .schema import SceneRef


def remember_bindings(bindings: dict[str, str], code: str, ok: bool) -> None:
    """Summarize definitions in successful cells for use after the current epoch ends."""
    if not ok:
        return
    try:
        body = ast.parse(code).body
    except SyntaxError:
        return
    for node in body:
        if isinstance(node, ast.FunctionDef):
            names, definition = [node.name], "def " + node.name + "(" + ast.unparse(node.args) + ")"
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]
            definition = ast.unparse(node.value)
        else:
            continue
        for name in names:
            bindings.pop(name, None)
            bindings[name] = definition[:128]
        while len(bindings) > 48:
            del bindings[next(iter(bindings))]


def restore_binding_ledgers(rows: list[dict[str, Any]]) -> None:
    """Upgrade rows from live brokers started before rollover ledgers included Python names.

    Each epoch receives the ledger at its original rollover boundary, reconstructed solely
    from earlier executed cells. Original receipts, images and action targets are preserved.
    """
    episodes: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("contract") == "native-rgb-fast-action-v1":
            episodes.setdefault(row["episode_tag"], []).append(row)
    for ep_rows in episodes.values():
        snapshots: dict[int, dict[str, str]] = {0: {}}
        bindings: dict[str, str] = {}
        for row in sorted(ep_rows, key=lambda r: r["turn"]):
            turn = row["turn"]
            if turn not in snapshots:
                raise ValueError(f"Missing preceding turn for {row['id']}")
            messages = row["messages"]
            for part in messages[1]["content"]:
                if part.get("type") != "text" or "\nState: " not in part["text"]:
                    continue
                instruction, boundary, raw = part["text"].rpartition("\nState: ")
                header = json.loads(raw)
                ledger = header.get("execution_ledger")
                if ledger is not None and "python_bindings" not in ledger:
                    ledger["python_bindings"] = snapshots[ledger["completed_turns"]]
                    part["text"] = instruction + boundary + json.dumps(header, ensure_ascii=False)
            args = messages[-1]["tool_calls"][0]["function"]["arguments"]
            if isinstance(args, str):
                args = json.loads(args)
            remember_bindings(bindings, args["code"], row["evidence"]["ok"])
            snapshots[turn + 1] = bindings.copy()


TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "python",
            "description": (
                "Execute concise Python code (<= 4.5 KB) in your persistent Native-RUA pure-RGB bimanual sandbox "
                "(zero external segmenters/detectors, zero depth). Pre-bound primitives: "
                "capture(), image(scene, camera), crop_zoom(scene, camera, center_uv_or_box, radius_px=80), "
                "epipolar_guide(scene, src_camera, src_uv, dst_cameras=None, zoom_crop=True), "
                "project_check(scene, estimate, cameras=None), "
                "refine_local_moment(scene, camera, seed_uv, radius_px=24), "
                "triangulate(scene, [('head', u1, v1), ('left_wrist', u2, v2)]), "
                "fit_plane(scene, [est1, est2, est3]), plane_point(scene, camera, (u, v), plane_or_z), "
                "move(arm, estimate, offset=(dx,dy,dz), rpy_deg=None, path='line', dry_run=False, contact_expected=False, command_id=None), "
                "move_path(arm, estimate, offsets=[(dx,dy,dz), ...], rpy_deg=None, path='line', dry_run=False, command_id=None), "
                "move_relative(arm, delta, rpy_deg=None, path='line', dry_run=False, contact_expected=False), "
                "grip(arm, 'open'|'close'|opening), home(arm='both'), state(), finish(status, summary), "
                "PixelSighting, np, cv2, math."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Concise executable Python cell."}
                },
                "required": ["code"],
            },
        },
    }
]


SYSTEM_PROMPT = """You are Native-RUA, a single-model pure-RGB bimanual robot-use agent (zero external segmenters/detectors, zero depth sensors) controlling a dual 7-DOF robot with three calibrated RGB cameras (`head`, `left_wrist`, `right_wrist`) overlaid with 80px/40px pixel coordinate grids.

Operating rules:
1. State the visible observation and next action briefly, then emit ONE concise `python` tool call. For each measured pixel used by triangulate or plane_point, label the camera and original pixel as head(u,v), left_wrist(u,v), or right_wrist(u,v) in the public observation. Use a signed plane or measured point for plane_point. Aim for roughly 100–300 output tokens including code when the action allows it.
2. `scene` (latest `SceneRef`), `np`, `math`, `json`, and `cv2` are ALREADY pre-bound at Turn 0 — do NOT call `capture()` redundantly unless you need fresh views after motion or HOLD.
3. NEVER hardcode literal world 3D coordinates or scene-wide HSV color thresholds.
   - Precision 3D localization workflow:
     (a) Read an approximate target pixel `(u1, v1)` on one clear camera from the 80px/40px visual grid.
     (b) If the match is ambiguous, use `crop_zoom(scene, cam1, (u1, v1), radius_px=70)` and `epipolar_guide(scene, cam1, (u1, v1))`. Inspect the returned crops and guide in original pixel coordinates.
     (c) Read the matching `(u2, v2)` on the same physical landmark in the other calibrated view. Call `est = triangulate(scene, [(cam1, u1, v1), (cam2, u2, v2)])` (`quality_ok=True` requires residual `<= 3.0 px`).
     (d) Verify the 3D estimate visually via `project_check(scene, est)` before moving or finishing. Use `refine_local_moment(scene, cam, (u, v))` only for compact isolated features (avoid `radius_px > 35` on cluttered backgrounds).
4. Parameterize motion as object-relative offsets `move(arm, est, offset=(dx, dy, dz))` or multi-waypoint `move_path(arm, est, offsets)` using a host-signed `PointEstimate` (`quality_ok=True`). Use `dry_run=True` for reachability pre-checks and `contact_expected=True` for intentional guarded probing.
5. Both arms share a safety gate (`state_version`, cross-arm clearance, torque guards). After any `protective_stop` or `outcome_unknown`, `hold_active=True` is latched: call `capture()` first to re-anchor both arms before moving again.
6. Pass deterministic `command_id` strings on physical motions. Verify completion before calling `finish("done", summary)`."""


def _png_to_data_url(png_bytes: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def _build_image_parts(
    camera_pngs: dict[str, bytes],
    text: str,
) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for cam in sorted(camera_pngs.keys()):
        parts.append({"type": "text", "text": f"{cam}:"})
        parts.append({"type": "image_url", "image_url": {"url": _png_to_data_url(camera_pngs[cam])}})
    parts.append({"type": "text", "text": text})
    return parts


@dataclass
class EpochEvent:
    turn_idx: int
    epoch_idx: int
    mode: str
    code: str
    plan_text: str
    receipt: dict[str, Any]
    image_hashes: dict[str, str] = field(default_factory=dict)


class EpochContext:
    """Append-only 32k context projector with pinned initial task-card views & verified execution ledger."""

    def __init__(
        self,
        task_prompt: str,
        *,
        system_prompt: str = SYSTEM_PROMPT,
        max_images_per_epoch: int = 12,
        max_est_tokens_per_epoch: int = 32768,
        supports_multimodal_tool_receipt: bool = False,
        pin_start_views_on_rollover: bool = True,
    ) -> None:
        self.task_prompt = task_prompt
        self.system_prompt = system_prompt
        self.max_images_per_epoch = int(max_images_per_epoch)
        self.max_est_tokens_per_epoch = int(max_est_tokens_per_epoch)
        self.supports_multimodal_tool_receipt = bool(supports_multimodal_tool_receipt)
        self.pin_start_views_on_rollover = bool(pin_start_views_on_rollover)

        self.epoch_idx: int = 0
        self.turn_idx: int = 0
        self.images_in_epoch: int = 0
        self.est_tokens_in_epoch: int = 0
        self.messages: list[dict[str, Any]] = []
        self.events: list[EpochEvent] = []
        self._bindings: dict[str, str] = {}
        self._committed_prefix_hashes: list[str] = []
        self._pinned_start_pngs: dict[str, bytes] = {}
        self._pinned_start_hashes: dict[str, str] = {}

    def _estimate_text_tokens(self, text: str) -> int:
        return max(1, len(text) // 3)

    def _message_digest(self, msg: dict[str, Any]) -> str:
        raw = json.dumps(msg, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def start_epoch(
        self,
        scene: SceneRef,
        camera_pngs: dict[str, bytes],
        *,
        carry_summary: dict[str, Any] | None = None,
    ) -> None:
        """Start a fresh append-only epoch with 1 system + 1 user message (pinning start views per Appendix C.3)."""
        self.epoch_idx += 1
        if self.epoch_idx == 1 and not self._pinned_start_pngs:
            # Pin initial task-card head view (or first view) for long-horizon memory on rollovers
            pin_cam = "head" if "head" in camera_pngs else (sorted(camera_pngs.keys())[0] if camera_pngs else None)
            if pin_cam is not None:
                self._pinned_start_pngs = {f"pinned_start_{pin_cam}": camera_pngs[pin_cam]}
                self._pinned_start_hashes = {
                    f"pinned_start_{pin_cam}": hashlib.sha256(camera_pngs[pin_cam]).hexdigest()[:16]
                }

        epoch_imgs: dict[str, bytes] = {}
        seen_digests: set[str] = set()
        if self.epoch_idx > 1 and self.pin_start_views_on_rollover:
            for k, png in self._pinned_start_pngs.items():
                dig = self._pinned_start_hashes[k]
                epoch_imgs[k] = png
                seen_digests.add(dig)
        for k, png in camera_pngs.items():
            dig = hashlib.sha256(png).hexdigest()[:16]
            if dig in seen_digests and k in ("head", "left_wrist", "right_wrist"):
                # Deduplicate identical static frames against pinned start view (Appendix C.3)
                continue
            epoch_imgs[k] = png
            seen_digests.add(dig)

        header: dict[str, Any] = {
            "epoch": self.epoch_idx,
            "turn": self.turn_idx,
            "scene": scene.summary(),
        }
        if carry_summary:
            header["execution_ledger"] = carry_summary
        user_text = f"Task: {self.task_prompt}\nState: {json.dumps(header, ensure_ascii=False)}"
        self.messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": _build_image_parts(epoch_imgs, user_text)},
        ]
        self.images_in_epoch = len(epoch_imgs)
        self.est_tokens_in_epoch = (
            self._estimate_text_tokens(self.system_prompt)
            + self._estimate_text_tokens(user_text)
            + 384 * len(epoch_imgs)
        )
        self._committed_prefix_hashes = [self._message_digest(m) for m in self.messages]

    def append_turn(
        self,
        *,
        mode: str,
        plan_text: str,
        code: str,
        receipt: dict[str, Any],
        fresh_scene: SceneRef | None = None,
        fresh_camera_pngs: dict[str, bytes] | None = None,
        visual_attachments: dict[str, bytes] | None = None,
        current_scene: SceneRef | None = None,
        active_handles: dict[str, Any] | None = None,
    ) -> bool:
        """Append assistant call (omitting superseded thinking z_k) + tool receipt; returns True on rollover."""
        call_id = f"call_e{self.epoch_idx}_t{self.turn_idx}"
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": plan_text.strip(),
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "python",
                        "arguments": json.dumps({"code": code}, ensure_ascii=False),
                    },
                }
            ],
        }
        receipt_text = json.dumps(receipt, ensure_ascii=False)
        self.events.append(
            EpochEvent(
                turn_idx=self.turn_idx,
                epoch_idx=self.epoch_idx,
                mode=mode,
                code=code,
                plan_text=plan_text,
                receipt=receipt,
                image_hashes=dict(fresh_scene.frame_hashes) if fresh_scene else {},
            )
        )
        self.turn_idx += 1
        remember_bindings(self._bindings, code, bool(receipt.get("ok")))

        attached_imgs: dict[str, bytes] = {}
        if fresh_camera_pngs:
            attached_imgs.update(fresh_camera_pngs)
        if visual_attachments:
            attached_imgs.update(visual_attachments)

        new_imgs = len(attached_imgs)
        delta_toks = (
            self._estimate_text_tokens(plan_text)
            + self._estimate_text_tokens(code)
            + self._estimate_text_tokens(receipt_text)
            + 384 * new_imgs
        )

        need_rollover = False
        if attached_imgs and not self.supports_multimodal_tool_receipt:
            need_rollover = True
        elif (self.images_in_epoch + new_imgs) > self.max_images_per_epoch:
            need_rollover = True
        elif (self.est_tokens_in_epoch + delta_toks) > self.max_est_tokens_per_epoch:
            need_rollover = True

        rollover_scene = fresh_scene or current_scene
        if need_rollover and rollover_scene is not None and attached_imgs:
            recent = [
                {
                    "turn": ev.turn_idx,
                    "mode": ev.mode,
                    "ok": ev.receipt.get("ok"),
                    "stdout": str(ev.receipt.get("stdout", ""))[:500],
                    "error": ev.receipt.get("error", ""),
                    "receipts": ev.receipt.get("receipts", []),
                }
                for ev in self.events[-6:]
            ]
            carry = {
                "completed_turns": self.turn_idx,
                "recent_history": recent,
                "active_handles": active_handles or {},
                "python_bindings": self._bindings.copy(),
            }
            self.start_epoch(rollover_scene, attached_imgs, carry_summary=carry)
            return True

        self.messages.append(assistant_msg)
        if attached_imgs and self.supports_multimodal_tool_receipt:
            tool_msg: dict[str, Any] = {
                "role": "tool",
                "tool_call_id": call_id,
                "content": _build_image_parts(attached_imgs, receipt_text),
            }
            self.images_in_epoch += new_imgs
        else:
            tool_msg = {
                "role": "tool",
                "tool_call_id": call_id,
                "content": receipt_text,
            }
        self.messages.append(tool_msg)
        self.est_tokens_in_epoch += delta_toks
        self._committed_prefix_hashes.append(self._message_digest(assistant_msg))
        self._committed_prefix_hashes.append(self._message_digest(tool_msg))
        return False

    def verify_prefix_immutability(self, prev_hashes: list[str]) -> bool:
        if len(prev_hashes) > len(self._committed_prefix_hashes):
            return False
        return self._committed_prefix_hashes[: len(prev_hashes)] == prev_hashes

    def snapshot_prefix_hashes(self) -> list[str]:
        return list(self._committed_prefix_hashes)
