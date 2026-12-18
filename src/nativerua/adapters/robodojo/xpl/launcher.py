"""Launch one NativeRUA episode through the official RoboDojo XPolicyLab evaluator."""
import json
import math
import os
from hashlib import sha256
from pathlib import Path
import re
import socket
import subprocess
import sys
import sysconfig
import tempfile
import time
from uuid import uuid4

from nativerua.core.files import save_json
from nativerua.resources import PACKAGE_ROOT, PROJECT_ROOT, RESOURCE_ROOT


BINDING = "robodojo-xpolicylab"
POLICY = "NativeRUA"
ENV_CONFIG = "arx_x5"
ADDITIONAL = "ckpt_name=no-checkpoint,action_type=joint"
GPU_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
BOOT = Path(__file__).with_name("boot.py")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _layout_selection(spec, official):
    task, init = spec["task"]["name"], spec["init"]
    if not re.fullmatch(r"[A-Za-z0-9_]+", task):
        raise ValueError("Invalid RoboDojo task name")
    group, layout = init.get("layout_group", 0), init["layout_id"]
    if any(type(value) is not int or value < 0 for value in (group, layout)):
        raise ValueError("RoboDojo layout group and ID must be nonnegative integers")
    sys.path[:0] = [str(official), str(official / "XPolicyLab")]
    from env.seed_manager.seed_manager import SeedManager

    manager = SeedManager({"num_envs": 1, "task_name": task, "config_name": ENV_CONFIG, "seed": group})
    manager.init_eval()
    if layout not in manager.seed_info:
        raise ValueError(f"Official task {task} group {group} has no layout ID {layout}")
    source = Path(manager.seed_info[layout]["scene_layout"]).resolve(strict=True)
    if sha256(source.read_bytes()).hexdigest() != init["sha256"]:
        raise ValueError(f"Official layout {source} differs from the spec SHA-256")
    return task, group, layout, source, [idx for idx in manager.seed_list if idx != layout]


def _seed_manifest(out, task, group, run_id, excluded):
    parent = out / "eval_result" / "RoboDojo" / task / POLICY / ENV_CONFIG / f"{group}_{ADDITIONAL}"
    # The official SeedManager reads this list and visits only the requested layout.
    save_json(parent / f"_resume_{run_id}.json", {"run_id": run_id, "success_nums": 0, "fail_nums": 0,
              "total_score": 0.0, "details": {}, "abandoned_layout_ids": excluded})
    return parent / run_id / "_result.json"


def _gpu_environment(backend, python, deps):
    uuid = backend["gpu_uuid"]
    if not GPU_UUID.fullmatch(uuid):
        raise ValueError("Specify the assigned backend.gpu_uuid")
    rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
                                   text=True, timeout=15)
    physical = dict(tuple(value.strip() for value in line.split(",")) for line in rows.splitlines())
    assigned = {physical.get(value.strip(), value.strip())
                for value in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")}
    if uuid not in physical.values() or uuid not in assigned:
        raise ValueError("Configured GPU is outside the visible CUDA allocation")

    env = os.environ.copy()
    env.update(backend.get("env", {}))
    env.update(CUDA_VISIBLE_DEVICES=uuid, NVIDIA_VISIBLE_DEVICES=uuid, PYTHONDONTWRITEBYTECODE="1",
               OMNI_KIT_ACCEPT_EULA=os.environ["OMNI_KIT_ACCEPT_EULA"],
               NATIVERUA_RESOURCE_ROOT=str(RESOURCE_ROOT.resolve()))
    for key in ("NATIVERUA_RESULT_DIR", "EVAL_ENV_TYPE"):
        env.pop(key, None)
    # Keep policy requests on the local machine even when the model uses a proxy.
    no_proxy = env.get("no_proxy") or env.get("NO_PROXY", "")
    env["NO_PROXY"] = env["no_proxy"] = ",".join(filter(None, (no_proxy, "localhost", "127.0.0.1")))
    paths = (str(deps) if deps else "", str(PACKAGE_ROOT.parent), env.get("PYTHONPATH", ""))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, paths))
    env["PATH"] = os.pathsep.join(filter(None, (str(python.parent), env.get("PATH", ""))))
    libraries = (*backend.get("library_dirs", []), env.get("LD_LIBRARY_PATH", ""))
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, libraries))
    return env


def _grade(out, spec, task, group, layout, official_file):
    official = _read(official_file)
    receipts = list((out / "records").glob("*/xpolicy-result.json"))
    if len(receipts) != 1 or official.get("eval_time") != 1 or len(official["details"]) != 1:
        raise RuntimeError("Expected one official layout grade and one NativeRUA verdict receipt")
    detail, = official["details"].values()
    receipt = _read(receipts[0])
    verdict = receipt.get("native_verdict") or {}
    score = detail.get("score")
    actor_file = receipts[0].with_name("result.json")
    actor = _read(actor_file)
    if (detail.get("layout_id") != layout or type(detail.get("success")) is not bool
            or type(score) not in (int, float) or not 0 <= score <= 1
            or receipt.get("episode_id") != spec["episode_id"] or receipt.get("valid") is not True):
        raise RuntimeError("Official layout, score or action count disagrees with the NativeRUA verdict receipt")
    if verdict:
        step = verdict.get("step")
        if (receipt.get("success") is not detail["success"] or type(receipt.get("score")) not in (int, float)
                or not math.isclose(receipt["score"], score, abs_tol=1e-8)
                or verdict.get("task_name") != task or verdict.get("eval_seed") != group or verdict.get("layout") != layout
                or type(step) is not int or step < 0):
            raise RuntimeError("Official layout, score or action count disagrees with the NativeRUA verdict receipt")
        if (actor.get("cleanup_errors") != [] or actor.get("errors") != [] or actor.get("end") != receipt.get("reason")
                or actor.get("step") != step or actor.get("success") is not detail["success"]):
            raise RuntimeError("NativeRUA episode completion disagrees with its XPolicyLab receipt")
    else:
        step = None
        if actor.get("cleanup_errors") != [] or actor.get("errors") != [] or actor.get("end") != receipt.get("reason"):
            raise RuntimeError("NativeRUA episode completion disagrees with its XPolicyLab receipt")
    return {**detail, "valid": True, "binding": BINDING, "episode_id": spec["episode_id"],
            "native_actions": step, "official_result": str(official_file), "actor_result": str(actor_file)}


def _kit_args(out, kit, renderer_index):
    isaac = Path(sysconfig.get_path("purelib")) / "isaacsim"
    args = [
        *(f"--ext-folder={isaac / part}" for part in ("exts", "extscache", "apps")),
        "--portable-root", str(kit), f"--/app/extensions/registryCache={kit/'registry'}",
        f"--/app/userConfigPath={kit/'data/user.config.json'}",
        f"--/app/tokens/cache={kit/'cache'}", f"--/app/tokens/data={kit/'data'}",
        f"--/app/tokens/app_documents={kit/'documents/app'}",
        f"--/app/tokens/shared_documents={kit/'documents/shared'}",
        f"--/app/tokens/omni_documents={kit/'documents'}",
        f"--/app/tokens/omni_cache={kit/'cache'}", f"--/app/tokens/omni_global_cache={kit/'cache/global'}",
        f"--/UJITSO/datastore/localCachePath={kit/'cache/DerivedDataCache'}",
        f"--/log/file={out/'kit.log'}",
        "--/app/settings/loadUserConfig=false", "--/app/settings/persistent=false",
        f"--/renderer/activeGpu={renderer_index}", "--/renderer/multiGpu/enabled=false",
        "--/renderer/multiGpu/autoEnable=false",
    ]
    if any(any(char.isspace() for char in arg) for arg in args):
        raise ValueError("IsaacLab Kit argument paths must not contain whitespace")
    return " ".join(args)


def _wait_server(port, process):
    for _ in range(300):
        if process.poll() is not None:
            break
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=.2):
                return
        except OSError:
            time.sleep(.1)
    raise RuntimeError("Official XPolicyLab policy server did not listen; see server.log")


def _evaluate(out, official, policy_python):
    from nativerua.adapters.robodojo.graphics import configure

    spec = _read(out / "run.json")["episode_spec"]
    backend = spec["backend"]
    task, group, layout, source, excluded = _layout_selection(spec, official)
    uuid = backend["gpu_uuid"]
    env = os.environ.copy()
    if env.get("CUDA_VISIBLE_DEVICES") != uuid or env.get("NVIDIA_VISIBLE_DEVICES") != uuid:
        raise ValueError("XPolicyLab evaluator requires the single assigned GPU mask")
    run_id = f"xpl-{uuid4().hex}"
    # A lost evaluator may already have applied an action. Fail this attempt
    # instead of letting the stock evaluator restart the same layout in-place.
    env.update(EVAL_NUM="1", ROBODOJO_RUN_ID=run_id, ROBODOJO_FATAL_RESTART_COUNT="3")
    official_file = _seed_manifest(out, task, group, run_id, excluded)
    save_json(out / "layout-selection.json", {"task": task, "layout_group": group, "layout_id": layout,
              "layout_path": str(source), "layout_sha256": spec["init"]["sha256"], "excluded_layout_ids": excluded})

    proof = configure(env, uuid)
    save_json(out / "graphics.json", proof)
    scratch = backend.get("cache_root") or env.get("NX_JOB_SCRATCH") or tempfile.gettempdir()
    kit = Path(tempfile.mkdtemp(prefix="nativerua-xpl-kit-", dir=scratch))
    for directory in ("cache", "data", "registry", "documents/app", "documents/shared"):
        (kit / directory).mkdir(parents=True)
    save_json(out / "kit-runtime.json", {"path": str(kit), "derived_cache": str(kit / "cache/DerivedDataCache")})

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    config = out / "deploy.yml"
    save_json(config, {"policy_name": POLICY, "protocol": "ws", "host": "127.0.0.1", "port": port,
              "task_name": task, "env_cfg_type": ENV_CONFIG, "action_type": "joint", "eval_batch": False,
              "seed": group, "result_dir": str(out / "records"), "nativerua_spec_file": str(out / "spec.json"),
              "nativerua_model_config_file": str(out / "model.json")})
    actor_env = dict(env, CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="")
    server = [str(policy_python), "-B", "-u", str(BOOT), "server", str(official), "--config-path", str(config)]
    client = [sys.executable, "-B", "-u", str(BOOT), "client", str(official), "--task_name", task,
              "--num_envs", "1", "--env_cfg_type", ENV_CONFIG, "--device_id", "0", "--policy_name", POLICY,
              "--protocol", "ws", "--host", "127.0.0.1", "--port", str(port), "--additional_info", ADDITIONAL,
              "--seed", str(group), "--headless", "--enable_cameras", "--kit_args",
              _kit_args(out, kit, proof["renderer_index"])]
    with (out / "server.log").open("xb") as server_log:
        process = subprocess.Popen(server, env=actor_env, cwd=out, stdout=server_log, stderr=subprocess.STDOUT)
        try:
            _wait_server(port, process)
            with (out / "client.log").open("xb") as client_log:
                subprocess.run(client, env=env, cwd=out, stdout=client_log, stderr=subprocess.STDOUT, check=True)
            grade = _grade(out, spec, task, group, layout, official_file)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
    save_json(out / "native-grade.json", grade)


def launch(spec, model, out):
    """Run the external evaluator and return fields for the standard episode result."""
    if os.environ.get("OMNI_KIT_ACCEPT_EULA") != "YES":
        raise ValueError("Provide OMNI_KIT_ACCEPT_EULA=YES in the invoking environment")
    backend = spec["backend"]
    options = backend.get("xpolicylab", {})
    timeout = options.get("timeout_s", 7200)
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("backend.xpolicylab.timeout_s must be a positive finite number")
    raw_source = backend["source"]
    official = Path(raw_source).expanduser().resolve(strict=True)
    for relative in ("XPolicyLab/setup_policy_server.py", "src/eval_client/main.py"):
        if not (official / relative).is_file():
            raise ValueError(f"Missing official RoboDojo evaluator file: {official / relative}")
    python = Path(backend["python"]).expanduser().absolute()
    policy_python = Path(options.get("policy_python", python)).expanduser().absolute()
    deps = Path(options["ws_deps"]).expanduser().resolve(strict=True) if options.get("ws_deps") else None
    env = _gpu_environment(backend, python, deps)

    tools = PROJECT_ROOT / "tools"
    if not (tools / "run_guarded.py").is_file():
        tools = Path(sys.prefix) / "share/nativerua/tools"
    # Keep guard helper imports independent of both the official checkout and its overlays.
    env["PYTHONPATH"] = os.pathsep.join((str(tools.parent), env["PYTHONPATH"]))
    guard = [str(python), "-B", str(tools / "run_guarded.py"), "--out", str(out / "guard"),
             "--allowed-uuids", backend["gpu_uuid"], "--timeout", str(timeout)]
    if options.get("gpu_enumeration_baseline"):
        baseline = Path(options["gpu_enumeration_baseline"]).expanduser().resolve(strict=True)
        guard.extend(("--gpu-enumeration-baseline", str(baseline)))
    guard.extend(("--", str(python), "-B", "-m", __name__, str(out), str(official), str(policy_python)))
    # The evaluator needs its output as cwd. Preserve the caller's resolution of model credential paths.
    child_model = dict(model)
    for key in ("api_key_file", "ca_file"):
        if child_model.get(key):
            child_model[key] = str(Path(child_model[key]).expanduser().absolute())
    save_json(out / "spec.json", spec)
    save_json(out / "model.json", child_model)
    with (out / "guard.log").open("xb") as log:
        completed = subprocess.run(guard, env=env, cwd=out, stdout=log, stderr=subprocess.STDOUT)
    proof = _read(out / "guard/gpu-proof.json")
    if proof.get("remaining_owned") or proof.get("cleanup_errors"):
        return {"binding": BINDING, "reason": "cleanup_failure", "error": proof.get("error"),
                "cleanup_errors": proof.get("cleanup_errors") or [{"resource": "xpolicylab_processes",
                                   "message": "GPU guard found remaining evaluator descendants"}]}
    if completed.returncode or proof.get("error") or proof.get("task_gpu_uuids") != [backend["gpu_uuid"]]:
        fault = proof.get("error") or {}
        return {"binding": BINDING, "reason": "time_limit" if fault.get("type") == "TimeoutError"
                else "xpolicylab_evaluation_failure",
                "error": {"guard": fault, "returncode": completed.returncode,
                          "message": "Evaluator or GPU proof failed; see guard.log, client.log and server.log"}}
    grade_path = out / "native-grade.json"
    grade = _read(grade_path)
    actor_file = Path(grade["actor_result"])
    actor = _read(actor_file)
    reason = actor["end"]
    return {"binding": BINDING, "valid": True, "state": "finished" if reason in {"finish", "episode_over"}
            else "policy_failure", "reason": reason, "private_outcome_ref": str(grade_path),
            "upstream_result_ref": str(actor_file), "actor": {"model_turns": actor["turns"],
            "python_cells": actor["cells"], "sdk_calls": sum(actor["robot_calls"].values()), "engine": "NativeRUA"}}


if __name__ == "__main__":
    _evaluate(*(Path(value) for value in sys.argv[1:]))
