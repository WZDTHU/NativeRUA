"""Entry point for NativeRUA episode runs, static admission checks, and batch reports."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys


def _json(value):
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def doctor(config):
    """Inspect declared local paths and GPU identity without importing a simulator."""
    path = Path(config).expanduser().resolve(strict=True)
    spec = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict):
        raise ValueError("Episode configuration must be a JSON object")
    backend = spec.get("backend", {})
    if not isinstance(backend, dict):
        raise ValueError("backend must be an object")
    checks = []
    name = backend.get("name")
    checks.append({"field": "backend.name", "value": name,
                   "passed": isinstance(name, str) and bool(re.fullmatch(r"[a-z][a-z0-9_]*", name)),
                   "requirement": "A backend name such as libero or robodojo"})
    for field, kind in (("python", "executable"), ("source", "directory")):
        value = backend.get(field)
        target = Path(value).expanduser().resolve() if isinstance(value, str) and value.strip() else None
        passed = bool(target and (target.is_dir() if kind == "directory"
                                  else target.is_file() and os.access(target, os.X_OK)))
        checks.append({"field": "backend." + field, "value": str(target) if target else value,
                       "passed": passed, "requirement": kind})
    gpu = backend.get("gpu_uuid")
    checks.append({"field": "backend.gpu_uuid", "value": gpu,
                   "passed": isinstance(gpu, str) and bool(re.fullmatch(
                       r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", gpu)),
                   "requirement": "An explicit physical GPU UUID; allocation is checked at launch"})
    return {"scope": "static_configuration", "config": str(path),
            "config_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "environment_started": False, "passed": all(check["passed"] for check in checks),
            "checks": checks}


def _parser():
    parser = argparse.ArgumentParser(prog="nativerua", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run one episode with the configured official environment")
    run.add_argument("--config", required=True, help="Episode JSON")
    run.add_argument("--model-config", required=True, help="Model JSON; credentials stay in environment variables")
    run.add_argument("--out", required=True, help="A new output directory")
    run.add_argument("--script", help="Public Python cells for an authored control check")
    check = commands.add_parser("doctor", help="Check config paths and GPU UUID spelling")
    check.add_argument("--config", required=True)
    report = commands.add_parser("report", help="Read all cases from one fixed batch without running episodes")
    report.add_argument("--batch", required=True, help="Batch JSON or directory containing batch-result.json")
    report.add_argument("--json", action="store_true", help="Print the complete evidence report as JSON")
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        if args.command == "run":
            from nativerua.harness.run import run
            result = run(args.config, args.out, args.model_config, script=args.script)
            _json(result)
            return 0 if result.get("valid") is True else 2
        if args.command == "doctor":
            report = doctor(args.config)
            _json(report)
            return 0 if report["passed"] else 1
        if args.command == "report":
            from nativerua.harness.evaluation import format_report, report_batch
            report = report_batch(args.batch)
            _json(report) if args.json else print(format_report(report))
            return 0 if report["evidence_complete"] else 1
        raise ValueError(f"Unknown command: {args.command}")
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"nativerua: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
