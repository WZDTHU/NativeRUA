"""Run the NativeRUA agent, runtime and harness on an existing official environment."""
import argparse
import importlib
import json
from pathlib import Path
import traceback
import uuid

from nativerua.harness.episode import HarnessEpisode
from nativerua.harness.config import build_settings
from nativerua.core.models.client import ModelClient
from nativerua.core.files import save_json
from nativerua.core.memory.session import MemorySession


SESSIONS = {"libero": "nativerua.adapters.libero.session", "robodojo": "nativerua.adapters.robodojo.session",
            "behavior": "nativerua.adapters.behavior.session"}
EXTRA_SESSIONS = {"robotwin": "nativerua.adapters.robotwin.session",
                  "robocasa": "nativerua.adapters.robocasa.session",
                  "tianji_robot": "nativerua.adapters.tianji_robot.session"}


def run(config, output, model_config, script=None):
    spec = json.loads(Path(config).read_text())
    model = json.loads(Path(model_config).read_text())
    if any(key in model for key in ("api_key", "authorization", "access_token", "password")):
        raise ValueError("Model credentials must be referenced by api_key_env or api_key_file")
    spec.setdefault("episode_id", "episode-" + uuid.uuid4().hex)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    save_json(output / "run.json", {"engine": "NativeRUA", "upstream_nativerua": "e0190ddb757955131578e9f9071f4ee8e7113f7a",
              "episode_spec": spec, "model": model, "script": str(script) if script else None})
    profile = spec.get("harness", {})
    settings = build_settings(spec, model, script)
    result = {"schema": "nativerua.episode-result/v1", "episode_id": spec["episode_id"],
              "engine": "NativeRUA", "state": "infrastructure_failure", "valid": False,
              "private_outcome_ref": None, "cleanup_errors": []}
    session = wrapped = episode = None
    try:
        name = spec["backend"].get("name")
        binding = spec["backend"].get("binding", "native")
        if binding == "xpolicylab" and name == "robodojo":
            from nativerua.adapters.robodojo.xpl.launcher import BINDING, launch

            result["binding"] = BINDING
            if settings.script:
                raise ValueError("RoboDojo XPolicyLab requires a model policy; omit --script")
            if profile.get("session_module") or profile.get("implementation", "nativerua") != "nativerua":
                raise ValueError("RoboDojo XPolicyLab uses the NativeRUA policy and session")
            result.update(launch(spec, model, output))
            return result
        if name == "tianji_robot":
            from nativerua.adapters.tianji_robot.session import run_episode_from_spec

            result.update(run_episode_from_spec(spec, model, output))
            return result
        if binding != "native":
            raise ValueError(f"Unsupported binding {binding!r} for backend {name!r}")
        module = profile.get("session_module", SESSIONS.get(name) or EXTRA_SESSIONS.get(name))
        if not module:
            raise ValueError("Register an NativeRUA adapter module for this backend")
        session = importlib.import_module(module).create_session(spec, output)
        use_memory = bool(profile.get("memory", name != "robodojo"))
        wrapped = MemorySession(session, spec["episode_id"]) if use_memory else session
        if profile.get("implementation", "nativerua") != "nativerua":
            raise ValueError("New evaluations run NativeRUA only; use retained historical NativeRUA results")
        effective_model = dict(model)
        for key in ("context_tokens", "context_window_tokens", "recent_turns"):
            if key in profile and key not in effective_model:
                effective_model[key] = profile[key]
        effective_model.setdefault("context_reprojection_retries", 1)
        episode = HarnessEpisode(wrapped, settings, output / "records", model_config=effective_model, model_factory=ModelClient)
        episode.run()
        upstream = json.loads((episode.rec.dir / "result.json").read_text())
        native_error = wrapped.infrastructure_failure
        grade_missing = episode.end == "stagnation" and (
            not session.private_outcome_path or type(upstream.get("verdict", {}).get("success")) is not bool
        )
        infra = bool(native_error or episode.errors or grade_missing or episode.end in
                     {"error", "gateway_error", "unknown", "infrastructure_failure"})
        reason = episode.end
        if infra and episode.end in {"stagnation", "episode_over", "finish"}:
            if native_error:
                reason = (native_error.get("code") if isinstance(native_error, dict) else None) or "native_failure"
            else:
                reason = "cleanup_failure" if episode.cleanup_errors else "finalization_failure"
        result.update(valid=not infra,
                      state="infrastructure_failure" if infra else "finished" if episode.end in {"finish", "episode_over"} else "policy_failure",
                      reason=reason, private_outcome_ref=str(session.private_outcome_path)
                      if not infra and session.private_outcome_path else None,
                      upstream_result_ref=str(episode.rec.dir / "result.json"),
                      actor={"model_turns": episode.turns, "python_cells": episode.cells,
                             "sdk_calls": sum(episode.robot_calls.values()), "engine": "NativeRUA"})
        if infra:
            result["error"] = {"native": native_error, "episode": episode.errors}
            if grade_missing:
                result["error"]["episode"] = [*episode.errors, "No native grade for stagnation exit"]
    except Exception as error:
        result.update(reason=str(getattr(error, "code", type(error).__name__)),
                      error={"type": type(error).__name__, "message": str(error)})
        save_json(output / "failure.json", {**result["error"], "traceback": traceback.format_exc()})
    finally:
        if wrapped is not None:
            try:
                wrapped.close()
            except Exception as error:
                result["cleanup_errors"].append({"resource": "session", "message": str(error)})
        elif session is not None:
            try:
                session.close()
            except Exception as error:
                result["cleanup_errors"].append({"resource": "session", "message": str(error)})
        close_error = getattr(wrapped, "close_error", None)
        if close_error and not result["cleanup_errors"]:
            result["cleanup_errors"].append({"resource": "session", **close_error})
        if result["cleanup_errors"]:
            result.update(valid=False, state="infrastructure_failure", reason="cleanup_failure",
                          private_outcome_ref=None)
        save_json(output / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--script", help="Python cell script, split by # %%")
    args = parser.parse_args()
    result = run(args.config, args.out, args.model_config, args.script)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
