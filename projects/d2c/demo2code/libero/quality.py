"""Insert fresh visual decisions after unexpected motion feedback in successful demos."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import socket

from projects.d2c.demo2code.integrity import verify_completion
def publish(path: Path, payload: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path

from .compile import turn_limit
from .feedback import MOTIONS, attach_feedback


def regroup_after_feedback(cells, cap):
    moves, mandatory, old = [], set(), set()
    needs_split = False
    for cell in cells:
        code = cell["code"]
        statements = ast.parse(code).body
        warned = False
        for i, call in enumerate(cell["calls"]):
            if call["name"] not in MOTIONS:
                continue
            if warned:
                needs_split = True
            moves.append(ast.get_source_segment(code, statements[i]))
            warned = bool(call["feedback"]["observation_required"])
            if warned:
                mandatory.add(len(moves))
        if moves:
            old.add(len(moves))
    if not needs_split:
        return None, "boundaries already respected"
    cuts = {0, len(moves), *mandatory}
    budget = cap - 1
    if len(cuts) - 1 > budget:
        return None, "too many required observations"
    target = min(budget, max(len(cuts) - 1, (len(moves) + 3) // 4))
    while len(cuts) - 1 < target:
        available = old - cuts or set(range(1, len(moves))) - cuts
        if not available:
            break
        cuts.add(max(sorted(available), key=lambda x: min(abs(x - y) for y in cuts)))
    boundaries = sorted(cuts)
    blocks = ["robot.state()\nrobot.look('agentview')"]
    for a, b in zip(boundaries, boundaries[1:]):
        blocks.append("\n".join([*moves[a:b], "robot.look('agentview')"]))
    return "\n\n# %%\n".join(blocks) + "\n", {"motion_boundaries": boundaries,
                                                "required_observations": sorted(mandatory)}


def check(args):
    source_root, output, item = args
    source = item["source"]
    work = output / item["id"]
    check_path = work / "quality-check.json"
    if check_path.exists():
        return json.loads(check_path.read_text())["status"]
    run = Path(item["run_dir"])
    verify_completion(run, source)
    cells = [json.loads(s) for s in (run / "cells.jsonl").read_text().splitlines()]
    try:
        attach_feedback(cells, run)
        script, plan = regroup_after_feedback(cells, turn_limit(source["suite"]))
    except (KeyError, ValueError) as error:
        script, plan = None, str(error)
    status = plan if script is None else "screen failed"
    if script:
        from .screen import simulate
        info = json.loads((Path(item["script"]).parent / "baseline.json").read_text())
        index = info["demo_index"]
        pack = source_root / info["suite"] / (info["task"] + "_demo.hdf5")
        ok, steps, executed = simulate(script, pack, info)
        if ok:
            work.mkdir(parents=True, exist_ok=True)
            (work / "candidate.py").write_text(executed)
            publish(work / "segments.json", plan)
            publish(work / "screen.json", dict(suite=info["suite"], task=info["task"], index=index, baseline=info,
                    host=socket.gethostname(), winner="observe-after-feedback", native_screen_steps=steps,
                    code_sha256=hashlib.sha256(executed.encode()).hexdigest(), source_run=str(run)))
            status = "prepared"
    publish(check_path, dict(status=status, source_code_sha256=item["code_sha256"], source_run=str(run)))
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if socket.gethostname().split(".")[0] != "eval-node":
        raise RuntimeError("Native physics screening is assigned to eval-node")
    cases = [(args.source, args.output, item) for item in json.loads(args.manifest.read_text())["episodes"]
             if not (args.output / item["id"] / "quality-check.json").is_file()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        print(json.dumps(Counter(pool.map(check, cases, chunksize=1))), flush=True)


if __name__ == "__main__":
    main()
