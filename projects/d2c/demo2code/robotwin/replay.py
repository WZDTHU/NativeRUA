"""Run one frozen RoboTwin demonstration through the original NativeRUA Harness."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback

from .restore import CAMERAS, read_json


PHASES = ("read", "baseline_setup", "baseline_replay", "baseline_process", "compile", "candidate_startup",
          "candidate_setup", "candidate_harness", "candidate_replay", "terminal_capture", "export", "total")
COMPONENTS = ("replay.py", "restore.py", "baseline.py", "compile.py", "export.py")


class EpisodeFailure(RuntimeError):
    def __init__(self, status, kind, message):
        super().__init__(message)
        self.status = status
        self.kind = kind


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temp.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


@contextmanager
def child(command, log):
    with log.open("xb") as output:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    try:
        yield process
    finally:
        # Each simulator/Harness process group belongs only to this one attempt.
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        else:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            finally:
                # The leader may exit before any of its own subprocesses.
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)


def record_native_timings(attempt, timing):
    for name in ("native-start.json", "native-final.json"):
        with suppress(FileNotFoundError, KeyError, json.JSONDecodeError):
            timing.update(read_json(attempt / name)["timing_s"])


def native_infra(error):
    if error.get("type") in {"MemoryError", "ImportError", "ModuleNotFoundError", "FileNotFoundError", "OSError"}:
        return True
    message = error.get("message", "").lower()
    return any(hint in message for hint in ("out of memory", "cuda error", "device lost", "vulkan", "no space left"))


def child_failure(path, code, default_phase):
    if path.is_file():
        native = read_json(path)
        failure = native["error"]
        phase = native["phase"]
        if native_infra(failure):
            status, kind = "infrastructure_failure", failure["type"]
        elif failure["type"] in ("SceneMismatch", "UnStableError"):
            status = "baseline_failure" if phase.startswith("baseline") else "replay_failure"
            kind = "initial_state_mismatch" if failure["type"] == "SceneMismatch" else "unstable_scene"
        elif phase == "baseline_replay":
            status, kind = "baseline_failure", failure["type"]
        else:
            status, kind = "infrastructure_failure", failure["type"]
        return phase, EpisodeFailure(status, kind, failure["message"])
    return default_phase, EpisodeFailure("infrastructure_failure", "child_exit", f"Child process exited {code}")


def select_entry(manifest, entry_id):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", entry_id) or entry_id in {".", ".."}:
        raise ValueError("Invalid frozen episode ID")
    matches = [entry for entry in read_json(manifest)["episodes"] if entry["id"] == entry_id]
    if len(matches) != 1:
        raise ValueError(f"Expected a single frozen source entry for {entry_id}")
    entry = matches[0]
    source = entry["source"]
    if source["task"] != entry["task"] or source["seed"] != entry["seed"]:
        raise ValueError("Frozen task and seed disagree with archived source identity")
    return entry


def harness_result(attempt):
    harness = attempt / "harness"
    outer = read_json(harness / "result.json")
    if outer.get("valid") is not True or not outer.get("private_outcome_ref"):
        raise EpisodeFailure("infrastructure_failure", "harness_receipt", "Stock Harness has no valid native verdict")
    grade_path = Path(outer["private_outcome_ref"]).resolve(strict=True)
    raw_path = Path(outer["upstream_result_ref"]).resolve(strict=True)
    if not grade_path.is_relative_to(harness) or not raw_path.is_relative_to(harness):
        raise ValueError("Stock Harness receipts refer outside the attempt")
    grade, raw = read_json(grade_path), read_json(raw_path)
    native = read_json(attempt / "native-final.json")
    match = read_json(attempt / "initial-comparison.json")
    if match["ok"] is not True or match["initial_native_success"] is not False:
        raise EpisodeFailure("replay_failure", "initial_state_mismatch", "Initial scene does not match the archived baseline")
    if (type(grade.get("success")) is not bool or grade["success"] != native["native_grade"]
            or grade["success"] != native["status"]["success"] or grade["success"] != raw["success"]
            or grade["step"] != native["status"]["step"] or grade["step_limit"] != native["status"]["horizon"]
            or set(native["images"]) != set(CAMERAS)
            or any(frame["step"] != grade["step"] for frame in native["images"].values())):
        raise EpisodeFailure("infrastructure_failure", "verdict_mismatch", "Native and Harness receipts do not agree")
    if grade["success"] and raw["end"] != "episode_over":
        raise EpisodeFailure("replay_failure", "nonterminal_success", "The task did not terminate through its native grade")
    return grade, raw, native


def run_episode(manifest, entry, run_root, *, prepare_only=False, max_turns=None, budget_s=900):
    episode_dir = run_root / "episodes" / entry["id"]
    episode_dir.parent.mkdir(parents=True, exist_ok=True)
    prepared_path = episode_dir / "prepared.json"
    report_path = episode_dir / "report.json"
    attempt = episode_dir / "attempt-001"
    source_entry = episode_dir / "source-entry.json"
    baseline_dir = episode_dir / "baseline"
    program_dir = episode_dir / "program"
    candidate = program_dir / "candidate.py"
    program_plan = program_dir / "plan.json"
    existing_files = {path.name for path in episode_dir.iterdir()} if episode_dir.exists() else set()
    resumed = prepared_path.is_file()
    if resumed:
        if prepare_only or report_path.exists() or attempt.exists():
            raise FileExistsError(f"Existing episode outputs need an explicit archive before retry: {episode_dir}")
        prepared = read_json(prepared_path)
        if (read_json(source_entry) != entry or prepared["candidate_sha256"] != digest(candidate)
                or prepared["program_plan_sha256"] != digest(program_plan)
                or prepared["baseline_grade_sha256"] != digest(baseline_dir / "grade.json")
                or prepared["baseline_initial_sha256"] != digest(baseline_dir / "initial.json")):
            raise ValueError("Staged artifacts disagree with the selected source")
    else:
        if existing_files - {"dispatch.jsonl", "lane.log"}:
            raise FileExistsError(f"Existing episode outputs need an explicit archive before retry: {episode_dir}")
        episode_dir.mkdir(mode=0o700, exist_ok=True)
    total_start = time.perf_counter()
    report = {key: entry[key] for key in ("id", "task", "seed", "source", "episode")}
    report.update(schema="nativerua.robotwin-harness-episode/v2", manifest=str(manifest), host=socket.gethostname(),
                  pid=os.getpid(), slurm_job=os.getenv("SLURM_JOB_ID"), started_at=now(),
                  cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
                  timing_s={key: None for key in PHASES}, status="infrastructure_failure",
                  baseline_success=None, replay_success=None, compiled=False, candidate_started=False,
                  turns_executed=0, training_rows=0, export_report=None, attempt=None, failed_phase=None,
                  failure_kind=None)
    prior_elapsed = 0.0
    phase = "read"

    @contextmanager
    def measured(name):
        nonlocal phase
        phase = name
        started = time.perf_counter()
        atomic_json(episode_dir / "progress.json", {"id": entry["id"], "phase": phase, "pid": os.getpid(),
                    "started_at": report["started_at"], "updated_at": now()})
        try:
            yield
        finally:
            report["timing_s"][name] = time.perf_counter() - started

    try:
        package = Path(__file__).resolve().parent
        report["component_sha256"] = {name: digest(package / name) for name in COMPONENTS if (package / name).is_file()}
        if resumed:
            prior_elapsed = prepared["elapsed_s"]
            report.update(started_at=prepared["started_at"], baseline_success=True, compiled=True,
                          candidate_sha256=prepared["candidate_sha256"],
                          prepared_component_sha256=prepared["component_sha256"])
            report["timing_s"].update(prepared["timing_s"])
        else:
            with measured("read"):
                atomic_json(source_entry, entry)
                baseline_dir.mkdir()
                program_dir.mkdir()
            with measured("baseline_process"):
                command = [sys.executable, "-u", "-m", "projects.d2c.demo2code.robotwin.restore", "baseline",
                           "--source-entry", str(source_entry), "--output", str(baseline_dir)]
                with child(command, baseline_dir / "native.log") as process:
                    code = process.wait(timeout=1800)
                if code:
                    phase, error = child_failure(baseline_dir / "failure.json", code, "baseline_setup")
                    report["baseline_success"] = False if error.status == "baseline_failure" else None
                    raise error
                grade = read_json(baseline_dir / "grade.json")
                if any(grade[key] != entry[key] for key in ("task", "seed", "source")):
                    raise EpisodeFailure("infrastructure_failure", "source_identity", "Baseline receipt identifies a different source")
                report["timing_s"].update(grade["timing_s"])
                report["baseline_success"] = grade["success"] is True and grade["native_grade"] is True
                if not report["baseline_success"]:
                    phase = "baseline_replay"
                    raise EpisodeFailure("baseline_failure", "native_verdict", "Archived expert failed its native grade")
            with measured("compile"):
                from .compile import compile_candidate

                script, plan = compile_candidate(read_json(baseline_dir / "trace.json"),
                                                 read_json(baseline_dir / "tcp.json"), task=entry["task"])
                if not isinstance(script, str) or not script.strip():
                    raise ValueError("Compiler emitted no stock Harness program")
                with candidate.open("x", encoding="utf-8") as stream:
                    stream.write(script)
                atomic_json(program_plan, plan)
                report.update(compiled=True, candidate_sha256=digest(candidate))
            atomic_json(prepared_path, {"started_at": report["started_at"], "candidate_sha256": report["candidate_sha256"],
                         "program_plan_sha256": digest(program_plan), "component_sha256": report["component_sha256"],
                         "baseline_grade_sha256": digest(baseline_dir / "grade.json"),
                         "baseline_initial_sha256": digest(baseline_dir / "initial.json"), "timing_s": report["timing_s"],
                         "elapsed_s": time.perf_counter() - total_start})
        report["source_entry_sha256"] = digest(source_entry)
        if prepare_only:
            return None

        attempt.mkdir(mode=0o700)
        report["attempt"] = attempt.relative_to(run_root).as_posix()
        shutil.copyfile(candidate, attempt / "candidate.py")
        turn_limit = max_turns if max_turns is not None else max(30, len(read_json(program_plan)["turns"]) + 3)
        report["harness_max_turns"] = turn_limit
        with tempfile.TemporaryDirectory(prefix="rt2-", dir="/tmp") as temporary:
            address = Path(temporary) / "sim.sock"
            spec = {"episode_id": entry["id"] + "--attempt-001", "benchmark": "robotwin",
                    "backend": {"name": "robotwin", "python": sys.executable, "depth": False,
                                "egl_device": os.getenv("CUDA_VISIBLE_DEVICES"), "sim_socket": str(address)},
                    "task": {"name": entry["task"], "split": "demonstration"},
                    "init": {"seed": entry["seed"], "task_config": entry["task_config"]},
                    "harness": {"session_module": "projects.d2c.demo2code.robotwin.restore", "implementation": "nativerua",
                                "skills": False, "ladder": False, "depth": False, "images_max": 9,
                                "images_low": 6, "jpeg_quality": 85, "max_turns": turn_limit, "budget_s": budget_s,
                                "compact_progress_history": True, "stagnation_mode": "off"},
                    "diagnostic": {"source": "frozen official RoboTwin demonstration", "not_standard_seed_eval": True}}
            atomic_json(attempt / "episode.json", spec)
            atomic_json(attempt / "model.json", {"api_base": "http://127.0.0.1:9/v1", "model": "scripted-no-model-calls",
                                                  "record_actor_requests": True})
            server_command = [sys.executable, "-u", "-m", "projects.d2c.demo2code.robotwin.restore", "server", "--source-entry",
                              str(source_entry), "--output", str(attempt), "--baseline", str(baseline_dir),
                              "--socket", str(address)]
            with child(server_command, attempt / "demo-server.log") as server:
                with measured("candidate_startup"):
                    deadline = time.monotonic() + 180
                    while not address.is_socket():
                        if server.poll() is not None:
                            raise RuntimeError(f"Sim server exited {server.returncode} before listening")
                        if time.monotonic() >= deadline:
                            raise TimeoutError("Timed out waiting for the restored demo socket")
                        time.sleep(0.25)
                with measured("candidate_harness"):
                    command = [sys.executable, "-u", "-m", "nativerua.cli", "run", "--config", str(attempt / "episode.json"),
                               "--model-config", str(attempt / "model.json"), "--out", str(attempt / "harness"),
                               "--script", str(attempt / "candidate.py")]
                    atomic_json(attempt / "harness-command.json", command)
                    report["candidate_started"] = True
                    with child(command, attempt / "harness-console.log") as process:
                        code = process.wait(timeout=budget_s + 1950)
                    if code:
                        phase, error = child_failure(attempt / "native-failure.json", code, "candidate_harness")
                        raise error
                    if server.wait(timeout=130):
                        phase, error = child_failure(attempt / "native-failure.json", server.returncode, "candidate_harness")
                        raise error
            if (attempt / "native-failure.json").is_file():
                phase, error = child_failure(attempt / "native-failure.json", "native receipt", "candidate_harness")
                raise error
        grade, raw, native = harness_result(attempt)
        if (native["task"], native["seed"], native["source"]) != (entry["task"], entry["seed"], entry["source"]):
            raise EpisodeFailure("infrastructure_failure", "source_identity", "Native receipt is bound to a different source")
        report.update(replay_success=grade["success"], turns_executed=raw["cells"], native_step=grade["step"],
                      native_step_limit=grade["step_limit"], harness_end=raw["end"])
        if not report["replay_success"]:
            phase = "candidate_replay"
            raise EpisodeFailure("replay_failure", "native_verdict", f"Harness ended with {raw['end']}")
        with measured("export"):
            from .export import export_harness_run

            exported = export_harness_run(attempt / "harness", source_entry, attempt / "export")
            report.update(training_rows=exported["training_rows"], status="success",
                          export_report=(attempt / "export" / "exact-export-report.json").relative_to(run_root).as_posix())
    except Exception as error:
        status, kind = (error.status, error.kind) if isinstance(error, EpisodeFailure) else (
            {"compile": "compile_failure", "export": "export_failure"}.get(phase, "infrastructure_failure"),
            type(error).__name__,
        )
        report.update(status=status, failed_phase=phase, failure_kind=kind,
                      error={"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()})
        if status == "replay_failure":
            report["replay_success"] = False
        if (attempt / "harness" / "records").is_dir():
            try:
                from .export import archive_failed_attempt

                archive = archive_failed_attempt(attempt / "harness", attempt / "failure-evidence")
                report["turns_executed"] = max(report["turns_executed"], archive["actual_cells_indexed"])
                report["failure_evidence"] = (attempt / "failure-evidence").relative_to(run_root).as_posix()
            except Exception as diagnostic_error:
                report["failure_archive_error"] = str(diagnostic_error)
    record_native_timings(attempt, report["timing_s"])
    report["ended_at"] = now()
    report["timing_s"]["total"] = prior_elapsed + time.perf_counter() - total_start
    atomic_json(report_path, report)
    return report


def interrupt(_signum, _frame):
    raise KeyboardInterrupt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--only-id", required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true", help="Restore the baseline and compile without running a candidate")
    parser.add_argument("--max-turns", type=int, help="Override the turn limit based on the compiled plan")
    parser.add_argument("--budget-s", type=int, default=900)
    args = parser.parse_args(argv)
    if (args.max_turns is not None and args.max_turns < 1) or args.budget_s < 1:
        parser.error("Harness turn and time limits must be positive")
    signal.signal(signal.SIGTERM, interrupt)
    manifest = args.manifest.resolve(strict=True)
    entry = select_entry(manifest, args.only_id)
    report = run_episode(manifest, entry, args.run_root.resolve(), prepare_only=args.prepare_only,
                         max_turns=args.max_turns, budget_s=args.budget_s)
    if report is None:
        print(json.dumps({"id": entry["id"], "status": "prepared"}), flush=True)
        return 0
    print(json.dumps({k: report[k] for k in ("id", "status", "failed_phase", "failure_kind", "turns_executed",
                                             "training_rows", "timing_s")}, ensure_ascii=False), flush=True)
    return 2 if report["status"] == "infrastructure_failure" else 0


if __name__ == "__main__":
    raise SystemExit(main())
