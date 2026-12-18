"""Run one compiled candidate through the normal no-task-skills Harness and seal it."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import socket
import sys

import h5py
from nativerua.adapters.libero.demonstration import read_start
from projects.d2c.demo2code.integrity import seal_run, verify_completion
from nativerua.harness.run import run
from .baseline import baseline
from .compile import compile_candidate, turn_limit


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def screened_candidate(pack, index, prepared):
    report = json.loads((prepared / "screen.json").read_text())
    info = report["baseline"]
    with h5py.File(pack, "r") as h5:
        suite, task, bddl = (str(h5.attrs[k]) for k in ("suite", "task", "bddl"))
    state, _, model_sha = read_start(pack, index, suite, bddl)
    if (not report["winner"] or report["index"] != index or info["demo_index"] != index
            or (info["suite"], info["task"], info["bddl"]) != (suite, task, bddl)
            or info["initial_state_sha256"] != hashlib.sha256(state.tobytes()).hexdigest()
            or info["model_sha256"] != model_sha):
        raise ValueError("Screened code does not match the input demo")
    script = (prepared / "candidate.py").read_text()
    if (hashlib.sha256(script.encode()).hexdigest() != report["code_sha256"]
            or len(script.split("# %%")) > turn_limit(suite)):
        raise ValueError("Screened code or its turn count changed")
    for stmt in ast.parse(script).body:
        call = stmt.value if isinstance(stmt, ast.Expr) else None
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name) and call.func.value.id == "robot"
                and call.func.attr in {"goto", "gripper", "state", "look", "wait", "arc"}):
            raise ValueError("Unexpected SDK command in screened candidate")
        for arg in [*call.args, *(kw.value for kw in call.keywords)]:
            ast.literal_eval(arg)
    return info, script, json.loads((prepared / "segments.json").read_text())


def generated_candidate(pack, index, variant):
    baseline_info, start, recorded, observed, goals, grip = baseline(pack, index)
    # Targets measured in a successful native baseline include the actual grip-site frame.
    track = observed if baseline_info["native_success"] else recorded
    end = min(len(grip), (baseline_info["first_success"] or len(grip)) + 8)
    if variant == "contact":
        track = goals
        end = len(grip)
    cap = turn_limit(baseline_info["suite"])
    script, plan = compile_candidate(start, track[:end], grip[:end], dense=variant == "dense",
                                     max_turns=cap, settle=variant == "contact")
    return baseline_info, script, plan


def replay(pack, index, output, config, gpu_uuid, variant="sparse", prepared=None, expected_host=None):
    if variant not in {"sparse", "dense", "contact", "screened"} or (variant == "screened") != bool(prepared):
        raise ValueError("A screened attempt requires its prepared candidate directory")
    pack, output = Path(pack).resolve(), Path(output).resolve()
    if expected_host and socket.gethostname().split(".")[0] != expected_host:
        raise RuntimeError(f"LIBERO code replay is assigned to {expected_host}")
    baseline_info, script, plan = (screened_candidate(pack, index, Path(prepared)) if prepared else
                                   generated_candidate(pack, index, variant))
    output.mkdir(parents=True, exist_ok=False)
    write(output / "baseline.json", baseline_info)
    cap = turn_limit(baseline_info["suite"])
    policy = output / "candidate.py"
    policy.write_text(script)
    write(output / "segments.json", plan)
    suite, task = baseline_info["suite"], baseline_info["task"]
    source = dict(dataset="original-LIBERO", version="HDF5", task=task, episode=f"demo_{index}",
                  suite=suite, initial_state_sha256=baseline_info["initial_state_sha256"],
                  model_sha256=baseline_info["model_sha256"])
    spec = json.loads(Path(config).read_text())
    spec["episode_id"] = f"{suite}-{task}-demo_{index}-{variant}"
    spec["task"].update(suite=suite, task_id=baseline_info["task_index"], task_order_index=0,
                        name=task, bddl_sha256=baseline_info["bddl_sha256"])
    spec["init"] = dict(index=index, seed=0, path=str(pack), format="libero-demo-pack/v1")
    spec["protocol"].update(settle_steps=0, max_native_actions={
        "libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520
    }[suite], stop_on_native_success=True)
    spec["backend"].update(python=sys.executable, gpu_uuid=gpu_uuid)
    spec["harness"].update(skills=False, ladder=False, max_model_turns=cap + 1)
    model_config = output / "script-model.json"
    write(model_config, dict(api_base="http://127.0.0.1:9/v1", model="scripted-no-model-calls",
                             record_actor_requests=True))
    config_path = output / "episode.json"
    write(config_path, spec)
    result = run(config_path, output / "run", model_config, policy)
    native = {}
    if result.get("private_outcome_ref"):
        native = json.loads(Path(result["private_outcome_ref"]).read_text())
    audit = dict(host=socket.gethostname(), job=os.environ.get("SLURM_JOB_ID"), suite=suite, task=task,
                 revision=os.environ.get("LIBERO_REPLAY_REVISION"),
                 demo=index, variant=variant, baseline_success=baseline_info["native_success"],
                 native_success=native.get("success"), accepted=False, result_state=result.get("state"),
                 reason=result.get("error") or result.get("reason"), step=native.get("step"),
                 code_turns=(result.get("actor") or {}).get("python_cells"),
                 code_turn_limit=cap, code_sha256=hashlib.sha256(policy.read_bytes()).hexdigest())
    write(output / "candidate-result.json", audit)
    if result.get("valid") and native.get("success") is True and native.get("native_evaluator") == "LIBERO.check_success":
        ident = native["init_identity"]
        if (ident.get("requested_state_sha256") != source["initial_state_sha256"]
                or ident.get("actual_loaded_state_sha256") != source["initial_state_sha256"]
                or ident.get("demonstration_model_sha256") != source["model_sha256"]):
            raise ValueError("Successful scene differs from source demonstration")
        if not 0 < audit["code_turns"] <= cap:
            raise ValueError("Executed code turn count exceeds suite limit")
        sealed = seal_run(output / "run", source, initialization=baseline_info)
        verify_completion(sealed, source)
        audit.update(accepted=True, run_dir=str(sealed))
        write(output / "candidate-result.json", audit)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("index", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/libero.json"))
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--variant", choices=("sparse", "dense", "contact", "screened"), default="sparse")
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--expected-host", default=None)
    args = parser.parse_args()
    print(json.dumps(replay(args.pack, args.index, args.output, args.config,
                            args.gpu_uuid, args.variant, args.prepared,
                            expected_host=args.expected_host)), flush=True)


if __name__ == "__main__":
    main()
