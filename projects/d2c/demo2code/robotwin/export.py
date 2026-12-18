"""Export a successful scripted RoboTwin episode from actual NativeRUA records."""

import argparse
import importlib.util
import json
from pathlib import Path
import re

from projects.d2c.demo2code import integrity
from projects.d2c.demo2code.robotwin import dataset


CAMERAS = ("head", "left_wrist", "right_wrist")
CAPTION = re.compile(r"\[picture (\d+): (.+)\]")


def _require_cameras(pictures, location):
    if set(pictures) != set(CAMERAS):
        raise ValueError(f"Missing synchronized RoboTwin triplet in {location}: {sorted(pictures)}")
    return {name: pictures[name] for name in CAMERAS}


def _request_triplet(request, run, prior_call=None):
    messages = request["messages"]
    start = 0
    if prior_call is not None:
        matches = [i for i, message in enumerate(messages)
                   if message["role"] == "tool" and message.get("tool_call_id") == prior_call]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one previous tool receipt for {prior_call}")
        start = matches[0] + 1
    captions = {f"{cam} at the start" if prior_call is None else f"canonical current frame: {cam}": cam
                for cam in CAMERAS}
    for message in reversed(messages[start:]):
        content = message.get("content")
        if message["role"] != "user" or not isinstance(content, list):
            continue
        pictures = {}
        for label, asset in zip(content, content[1:]):
            if label.get("type") != "text" or asset.get("type") != "image":
                continue
            match = CAPTION.fullmatch(label.get("text", ""))
            if match is None or match[2] not in captions:
                continue
            camera = captions[match[2]]
            if camera in pictures:
                raise ValueError(f"Duplicate {camera} in request {request['turn']}")
            file = (run / asset["path"]).resolve(strict=True)
            if not file.is_relative_to(run) or integrity.digest(file) != asset["sha256"]:
                raise ValueError(f"Invalid exact input image {file}")
            pictures[camera] = {"path": file.relative_to(run).as_posix(), "sha256": asset["sha256"],
                                "picture_number": int(match[1])}
        if pictures:
            return _require_cameras(pictures, f"recorded request {request['turn']}")
    raise ValueError(f"No recorded synchronized triplet in request {request['turn']}")


def _recorded_frames(run, cell_number, *, strict=True):
    frames = {}
    for camera in CAMERAS:
        file = run / "frames" / f"cell{cell_number:03d}_{camera}.jpg"
        if file.is_file():
            frames[camera] = {"path": file.relative_to(run).as_posix(), "sha256": integrity.digest(file)}
    return _require_cameras(frames, f"recorded post-cell frames {cell_number}") if strict else frames


def _tool_receipt(messages, call_id):
    matches = [message for message in messages
               if message["role"] == "tool" and message.get("tool_call_id") == call_id]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one tool receipt for {call_id}")
    return matches[0]


def turn_evidence(run):
    """Join real requests, cells, transcript calls and immutable before/after images."""
    run = Path(run).resolve(strict=True)
    result = integrity.read(run / "result.json")
    requests = {row["turn"]: row for row in integrity.rows(run / "requests.jsonl")}
    cells = integrity.rows(run / "cells.jsonl")
    messages = integrity.read(run / "transcript.json")
    responses = [message["tool_calls"][0] for message in messages
                 if message["role"] == "assistant" and message.get("tool_calls")]
    prior_id = None
    prior_after = None
    evidence = []
    for cell in cells:
        turn = cell["turn"]
        call = responses[turn - 1]
        code = dataset.python_code({"tool_calls": [call]})
        if code != cell["code"]:
            raise ValueError(f"Actual assistant code and executable cell disagree at turn {turn}")
        request = requests[turn]
        if request["scope"] != "agent_loop_post_trim":
            raise ValueError("Unexpected Harness request scope")
        before = _request_triplet(request, run, prior_id)
        if prior_after is not None and before != prior_after:
            raise ValueError(f"Turn {turn} input is not the previous turn's observation")
        receipt = _tool_receipt(messages, call["id"])
        next_request = requests.get(turn + 1)
        if next_request is not None:
            after = _request_triplet(next_request, run, call["id"])
            next_receipt = _tool_receipt(next_request["messages"], call["id"])
            if cell["step_after"] != cell["step_before"]:
                frames = _recorded_frames(run, cell["cell"])
                if any(frames[cam]["sha256"] != after[cam]["sha256"] for cam in CAMERAS):
                    raise ValueError(f"Live actor images and post-cell evidence differ at turn {turn}")
            after_scope = "next_agent_loop_post_trim_request"
        else:
            if result["end"] != "episode_over" or turn != cells[-1]["turn"]:
                raise ValueError("Missing next actor observation for a non-terminal cell")
            after = _recorded_frames(run, cell["cell"])
            next_receipt = None
            after_scope = "terminal_post_cell_frames"
        evidence.append({"turn": turn, "cell": cell["cell"], "tool_call_id": call["id"],
                         "code": code, "request_scope": request["scope"], "before": before, "after": after,
                         "after_scope": after_scope, "actual_tool_receipt": receipt,
                         "next_visible_tool_receipt": next_receipt,
                         "execution": {key: cell[key] for key in ("output", "error", "stopped", "calls",
                                                                  "step_before", "step_after")}})
        prior_id = call["id"]
        prior_after = after
    return evidence


def archive_failed_attempt(harness_output, output):
    """Index a failed attempt's real partial records without assigning a training label."""
    harness_output = Path(harness_output).resolve()
    output = Path(output).resolve()
    index = output / "failure-evidence-index.json"
    if index.is_file():
        return integrity.read(index)
    output.mkdir(parents=True, exist_ok=True)
    issues = []

    def available(path, default):
        if not path.is_file():
            return default
        try:
            return integrity.read(path)
        except (OSError, TypeError, ValueError) as exc:
            issues.append(f"{path.name}: {exc}")
            return default

    def available_rows(path):
        if not path.is_file():
            return []
        rows = []
        with path.open(encoding="utf-8") as stream:
            for i, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except ValueError as exc:
                    issues.append(f"{path.name}:{i}: {exc}")
        return rows

    outer = available(harness_output / "result.json", {})
    ref = outer.get("upstream_result_ref")
    records = sorted(directory for directory in (harness_output / "records").glob("*") if directory.is_dir())
    run = Path(ref).resolve().parent if ref else records[0] if len(records) == 1 else None
    if run is not None and not run.is_relative_to(harness_output):
        raise ValueError("Failed attempt records point outside the attempt")
    evidence = []
    original_files = {}
    if run is not None:
        requests = {row["turn"]: row for row in available_rows(run / "requests.jsonl") if "turn" in row}
        cells = available_rows(run / "cells.jsonl")
        messages = available(run / "transcript.json", [])
        calls = [message["tool_calls"][0] for message in messages
                 if message.get("role") == "assistant" and len(message.get("tool_calls", ())) == 1]
        for cell in cells:
            turn, number = cell.get("turn"), cell.get("cell")
            if type(turn) is not int or type(number) is not int or turn < 1:
                issues.append("A recorded cell is missing its native turn or cell number")
                continue
            prior = calls[turn - 2]["id"] if 1 < turn <= len(calls) + 1 else None
            call = calls[turn - 1] if turn <= len(calls) else None
            call_id = None
            if call:
                try:
                    if dataset.python_code({"tool_calls": [call]}) == cell.get("code"):
                        call_id = call["id"]
                    else:
                        issues.append(f"turn {turn}: assistant code differs from its cell")
                except (KeyError, TypeError, ValueError) as exc:
                    issues.append(f"turn {turn}: unreadable tool call: {exc}")
            receipt = None
            before = {}
            after = _recorded_frames(run, number, strict=False)
            after_scope = "recorded_post_cell_frames" if after else None
            try:
                if turn in requests and (turn == 1 or prior is not None):
                    before = _request_triplet(requests[turn], run, prior)
                if call_id is not None:
                    receipt = _tool_receipt(messages, call_id)
                    if turn + 1 in requests:
                        after = _request_triplet(requests[turn + 1], run, call_id)
                        after_scope = "next_agent_loop_post_trim_request"
            except (KeyError, OSError, TypeError, ValueError) as exc:
                issues.append(f"turn {turn}: partial observation or reply: {exc}")
            evidence.append({"turn": turn, "cell": number, "code": cell.get("code"), "tool_call_id": call_id,
                             "actual_tool_receipt": receipt, "before": before, "after": after, "after_scope": after_scope,
                             "execution": {key: cell.get(key) for key in ("output", "error", "stopped", "calls",
                                                                          "step_before", "step_after")}})
        for name in ("requests.jsonl", "cells.jsonl", "transcript.json", "result.json", "private-outcome.json"):
            path = run / name
            if path.is_file():
                original_files[path.name] = {"path": path.relative_to(harness_output).as_posix(),
                                             "sha256": integrity.digest(path)}
    evidence_path = output / "turn-evidence.jsonl"
    if not evidence_path.exists():
        with evidence_path.open("x", encoding="utf-8") as stream:
            stream.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in evidence)
    report = {"schema": "nativerua.robotwin-harness-failed-evidence/v1", "raw_records": str(run) if run else None,
              "actual_cells_indexed": len(evidence), "training_rows": 0, "original_files": original_files,
              "issues": issues, "outer_result": outer}
    integrity.create(index, report)
    return report


def _model_message_parts(messages):
    for message in messages:
        if isinstance(message.get("content"), str):
            text = message["content"]
            message["content"] = [{"type": "text", "text": text}] if text else []
    return messages


def _isolated_stock_module(module, name):
    spec = importlib.util.spec_from_file_location(f"projects.d2c.demo2code.robotwin.{name}", module.__file__)
    isolated = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(isolated)
    return isolated


def _native_identity_binding(harness_output, run, source, outer):
    manifest_path = harness_output / "run.json"
    result_path = run / "result.json"
    grade_path = run / "private-outcome.json"
    final_path = harness_output.parent / "native-final.json"
    initial_path = harness_output.parent / "initial-comparison.json"
    manifest = integrity.read(manifest_path)
    spec = manifest["episode_spec"]
    result = integrity.read(result_path)
    native_grade = integrity.read(grade_path)
    final = integrity.read(final_path)
    initial = integrity.read(initial_path)
    identity = {"task": source["task"], "seed": source["seed"]}
    if (spec["task"]["name"] != identity["task"] or spec["init"]["seed"] != identity["seed"]
            or spec["init"]["task_config"] != source["task_config"]
            or outer["episode_id"] != spec["episode_id"] or Path(outer["private_outcome_ref"]).resolve() != grade_path
            or any(result.get(key) != value for key, value in identity.items())):
        raise ValueError("Frozen demo, session configuration and Harness record disagree on identity")
    if any(key in native_grade and native_grade[key] != value for key, value in identity.items()):
        raise ValueError("Explicit identity in the native verdict disagrees with the source")
    if any(key in final and final[key] != value for key, value in identity.items()) or (
            "source" in final and final["source"] != source):
        raise ValueError("Native final capture identifies a different frozen source")
    if (result["verdict"] != native_grade or initial.get("ok") is not True
            or final["status"]["step"] != native_grade["step"]
            or final["status"]["success"] != native_grade["success"]):
        raise ValueError("Native verdict, final status, or independent initial-state review is inconsistent")
    native_summary = final["native_grade"]
    if isinstance(native_summary, dict):
        native_summary = native_summary["success"]
    if type(native_summary) is not bool or native_summary != native_grade["success"]:
        raise ValueError("Independent native success and recorded outcome disagree")

    # RoboTwin's shared verdict contains outcome and step only. The original seal expects task and seed.
    # Bind missing identity fields for the stock checks without changing any digest or source log.
    sealed = _isolated_stock_module(integrity, "_robotwin_integrity")
    read = sealed.read

    def read_with_identity(path):
        raw = read(path)
        if Path(path).resolve() == grade_path:
            return {**identity, **raw}
        return raw

    sealed.read = read_with_identity
    attestation = {"identity": identity, "native_fields": sorted(native_grade),
                   "identity_fields_bound_for_stock_checks": [key for key in identity if key not in native_grade],
                   "native_success": native_grade["success"], "native_step": native_grade["step"],
                   "sha256": {str(path.relative_to(harness_output.parent)): integrity.digest(path)
                              for path in (manifest_path, result_path, grade_path, final_path, initial_path)}}
    return sealed, attestation


def _isolated_original_exporter(sealed):
    # Keep the original builder and its gates isolated from other users of the module.
    builder = _isolated_stock_module(dataset, "_robotwin_dataset")
    builder.read = sealed.read
    builder.verify_completion = sealed.verify_completion
    stock_views = builder.stage_views

    def compatible_views(episode, with_reasoning):
        for row in stock_views(episode, with_reasoning):
            _model_message_parts(row["prompt"])
            _model_message_parts(row["completion"])
            yield row

    builder.stage_views = compatible_views
    return builder


def export_harness_run(harness_output, source_entry, output, *, processor=None):
    """Verify the original replay seal and derive original-builder Qwen rows from actual requests."""
    harness_output = Path(harness_output).resolve(strict=True)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    entry = integrity.read(source_entry)
    source = entry.get("source", entry)
    if source["dataset"] != "robotwin":
        raise ValueError("This exact-request exporter supports RoboTwin source data")
    outer = integrity.read(harness_output / "result.json")
    run = Path(outer["upstream_result_ref"]).resolve(strict=True).parent
    if not run.is_relative_to(harness_output):
        raise ValueError("Harness result refers to a different output directory")
    sealed, attestation = _native_identity_binding(harness_output, run, source, outer)
    if (run / "completion.json").exists():
        sealed.verify_completion(run, source)
    else:
        run = sealed.seal_run(harness_output, source)
    evidence = turn_evidence(run)
    output.mkdir()
    import_manifest = output / "import-manifest.json"
    entry_id = entry.get("id") or outer["episode_id"]
    integrity.create(import_manifest, {"forbid_scaffolding": True, "episodes": [
        {"id": entry_id, "source": source, "split": "train", "run_dir": str(run),
         "provenance": {"request_scope": "agent_loop_post_trim", "engine": "NativeRUA", "benchmark": "robotwin"}},
    ]})
    builder = _isolated_original_exporter(sealed)
    data_dir = output / "sft"
    built = builder.build(import_manifest, data_dir)
    jsonl = data_dir / "code_only" / "train.jsonl"
    rows = integrity.rows(jsonl)
    if built["episodes"] != 1 or not rows:
        raise ValueError(f"Original dataset gates admitted no positive episode: {built}")
    request_by_turn = {row["turn"]: row for row in integrity.rows(run / "requests.jsonl")}
    evidence_by_turn = {row["turn"]: row for row in evidence}
    for row in rows:
        turn = int(row["id"].rsplit("-", 1)[1])
        actual = request_by_turn[turn]
        expected_prompt = _model_message_parts(dataset.normalize_messages(actual["messages"], run, data_dir / "images"))
        for message in expected_prompt:
            for part in message["content"]:
                if part.get("type") == "image":
                    part["path"] = "../" + part["path"]
        if row["prompt"] != expected_prompt or row["tools"] != actual["tools"]:
            raise ValueError(f"Training row {row['id']} differs from the actual post-trim request")
        if (dataset.python_code(row["completion"][0]) != evidence_by_turn[turn]["code"]
                or row["completion"][0]["tool_calls"][0]["id"] != evidence_by_turn[turn]["tool_call_id"]):
            raise ValueError(f"Training row {row['id']} differs from the actual executed tool call")
    with (output / "turn-evidence.jsonl").open("x", encoding="utf-8") as stream:
        stream.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in evidence)
    integrity.create(output / "native-identity-binding.json", attestation)
    report = {"schema": "nativerua.robotwin-harness-exact-export/v2", "raw_records": str(run),
              "actual_turns": len(evidence), "training_rows": len(rows), "training_jsonl": str(jsonl),
              "training_jsonl_sha256": integrity.digest(jsonl),
              "training_jsonl_relative": jsonl.relative_to(output).as_posix(),
              "request_scope": "agent_loop_post_trim", "terminal_after_scope": evidence[-1]["after_scope"],
              "source": source}
    if processor:
        from projects.d2c.demo2code.qwen import validate

        checked = validate(jsonl, processor, output / "qwen-processor-native.json")
        report["qwen_checked_rows"] = len(checked["samples"])
    integrity.create(output / "exact-export-report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("harness_output")
    parser.add_argument("source_entry")
    parser.add_argument("output")
    parser.add_argument("--processor")
    args = parser.parse_args(argv)
    print(json.dumps(export_harness_run(args.harness_output, args.source_entry, args.output, processor=args.processor),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
