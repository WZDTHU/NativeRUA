"""NativeRUA harness entrypoint for the Tianji pure-RGB bimanual robot adapter.

Supports:
- Direct CLI: ``python -m nativerua.adapters.tianji_robot --backend {cpu-sim,isaac-cat,isaac-ttt,snapshot} ...``
- Unified harness dispatch via ``nativerua.harness.run`` with ``backend.name == "tianji_robot"``.

Preserves Tianji's certified bimanual ``CommandGate``, pure-RGB active-vision geometry
primitives, and model-aligned ``PolicySession`` sandbox without external detectors or depth.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .backends.isaac_gateway import IsaacGatewayBackend
from .backends.real_tianji import RealTianjiSnapshotBackend
from .backends.sim_table import SimTableBackend
from .command_gate import CommandGate
from .host_runtime import BimanualHostRuntime
from .qwen_client import QwenVLLMClient
from .run_agent import main, run_episode

__all__ = ["main", "run_episode_from_spec"]


def run_episode_from_spec(
    spec: dict[str, Any],
    model: dict[str, Any],
    output: Path,
) -> dict[str, Any]:
    """Run one Tianji episode from an NativeRUA ``episode_spec`` + ``model`` config."""
    backend_cfg = spec.get("backend") or {}
    harness_cfg = spec.get("harness") or {}
    mode = str(backend_cfg.get("mode", "cpu-sim"))
    task_text = str(
        spec.get("instruction")
        or backend_cfg.get("task")
        or "Locate the target object using visual grid / epipolar_guide / triangulate, hover above it safely, and finish."
    )

    isaac_be: IsaacGatewayBackend | None = None
    if mode == "cpu-sim":
        backend: Any = SimTableBackend()
    elif mode in ("isaac-cat", "isaac-ttt"):
        gateway_url = str(backend_cfg.get("gateway_url", "http://127.0.0.1:19930"))
        split = str(backend_cfg.get("split", "val_sft"))
        episode_idx = int(backend_cfg.get("episode_idx", 0))
        isaac_be = IsaacGatewayBackend(
            gateway_url,
            task="cat_rd" if mode == "isaac-cat" else "ttt",
            split=split,
            episode_idx=episode_idx,
        )
        isaac_be.start()
        backend = isaac_be
    elif mode == "snapshot":
        snapshot_dir = str(backend_cfg.get("snapshot_dir", ""))
        if not snapshot_dir:
            raise ValueError("tianji_robot backend mode='snapshot' requires backend.snapshot_dir")
        backend = RealTianjiSnapshotBackend(snapshot_dir)
    else:
        raise ValueError(f"Unsupported tianji_robot backend mode: {mode!r}")

    gate = CommandGate(max_stale_versions=int(backend_cfg.get("max_stale_versions", 16 if isaac_be is not None else 2)))
    runtime = BimanualHostRuntime(
        backend,
        gate=gate,
        use_visual_grid=bool(harness_cfg.get("use_visual_grid", True)),
    )

    base_url = str(model.get("base_url") or model.get("api_base") or "http://127.0.0.1:18082/v1")
    model_name = str(model.get("model", "Qwen/Qwen3.5-9B"))
    temperature = float(model.get("temperature", 0.0))
    client = QwenVLLMClient(base_url, model_name, temperature=temperature)

    if isaac_be is not None and isaac_be.task_prompt_from_gateway and "instruction" not in spec:
        task_text = isaac_be.task_prompt_from_gateway

    out_dir = Path(output) / "records"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        trace = run_episode(
            runtime,
            client,
            task_text,
            max_turns=int(harness_cfg.get("max_turns", 8)),
            thinking_policy=str(harness_cfg.get("thinking_policy", "fast_reflect")),
            supports_multimodal_tool_receipt=bool(harness_cfg.get("supports_multimodal_tool_receipt", True)),
            out_dir=out_dir,
        )
    finally:
        if isaac_be is not None:
            isaac_be.close()

    return {
        "valid": True,
        "state": "finished" if trace.finished else "policy_failure",
        "reason": "finish" if trace.finished else "turn_limit",
        "grade": trace.grade,
        "episode_trace": str(out_dir / "episode_trace.json"),
    }
