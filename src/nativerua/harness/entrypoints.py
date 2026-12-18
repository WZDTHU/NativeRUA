"""Deployment bridge entry; lifecycle belongs to NativeRUA, not a second loop."""
import json
from pathlib import Path
from nativerua.core.files import save_json
from nativerua.harness.episode import HarnessEpisode
from nativerua.harness.config import HarnessSettings, build_settings
from nativerua.core.models.client import ModelClient
from nativerua.core.memory.session import MemorySession

def play(bridge, info, cfg, result_dir, *, model_factory=None):
    from nativerua.adapters.robodojo.xpl.session import RoboDojoSession

    spec_file = cfg.get("nativerua_spec_file")
    model_file = cfg.get("nativerua_model_config_file")
    if bool(spec_file) != bool(model_file):
        raise ValueError("XPolicyLab requires both NativeRUA configuration files")
    if not spec_file:
        session = RoboDojoSession(bridge, info)
        HarnessEpisode(session, HarnessSettings.from_config(cfg), Path(result_dir), model_config=cfg,
                       model_factory=model_factory or ModelClient).run()
        return

    spec = json.loads(Path(spec_file).read_text())
    model = json.loads(Path(model_file).read_text())
    settings = build_settings(spec, model)
    expected = {"task_name": spec["task"]["name"], "layout": int(spec["init"]["layout_id"]),
                "eval_seed": int(spec["init"].get("layout_group", 0))}
    if info and any(info.get(key) != value for key, value in expected.items()):
        raise ValueError("XPolicyLab evaluator task, seed or layout disagrees with the NativeRUA config")

    session = RoboDojoSession(bridge, info, episode_id=spec["episode_id"])
    wrapped = MemorySession(session, spec["episode_id"])
    episode = HarnessEpisode(wrapped, settings, Path(result_dir), model_config=model,
                             model_factory=model_factory or ModelClient)
    episode.run()
    verdict = bridge.verdict or {}
    has_verdict = type(verdict.get("success")) is bool
    clean_end = (not wrapped.infrastructure_failure and not episode.errors and not session.errors
                 and episode.end not in {"error", "gateway_error", "unknown", "infrastructure_failure"})
    valid = clean_end and (has_verdict or not verdict)
    progress = verdict.get("progress")
    score = float(progress) / 100 if type(progress) in (int, float) and 0 <= progress <= 100 else 0.
    save_json(episode.rec.dir / "xpolicy-result.json", {
        "episode_id": spec["episode_id"], "binding": "robodojo-xpolicylab", "valid": valid,
        "reason": episode.end,
        "success": verdict.get("success") if (valid and has_verdict) else None,
        "score": (1. if verdict["success"] else score) if (valid and has_verdict) else None,
        "steps_logged": session.step,
        "native_verdict": verdict, "camera_model": "stock_xpolicylab_head_and_wrist_fk",
        "errors": [*episode.errors, *session.errors],
    })
