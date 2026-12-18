"""Pair public SDK calls with their original native motion receipts for offline export."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


MOTIONS = {"goto", "gripper", "wait"}
READS = {"look", "state"}


def attach_feedback(cells, run):
    directory = Path(run) / "native/hexa-receipts"
    motions = {}
    for intent_file in directory.glob("*.intent.json"):
        intent = json.loads(intent_file.read_bytes())
        request = intent["request"]
        digest = hashlib.sha256(json.dumps(request, sort_keys=True, allow_nan=False).encode()).hexdigest()
        raw = intent_file.with_name(intent_file.name.replace(".intent.", ".receipt.")).read_bytes()
        receipt = json.loads(raw)
        if digest != intent["request_sha256"] or digest != receipt["request_sha256"]:
            raise ValueError("Native motion intent and receipt digest disagree")
        start = request["expected_version"]
        if start in motions or request["operation"] not in MOTIONS:
            raise ValueError("Ambiguous or unsupported native movement")
        motions[start] = (request, receipt["reply"], hashlib.sha256(raw).hexdigest())
    for cell in cells:
        step = cell["step_before"]
        statements = [s.value for s in ast.parse(cell["code"]).body if isinstance(s, ast.Expr)]
        for ordinal, call in enumerate(cell["calls"]):
            op = call["name"]
            if ordinal >= len(statements):
                raise ValueError("SDK receipt has no matching source statement")
            expr = statements[ordinal]
            if not isinstance(expr, ast.Call) or not isinstance(expr.func, ast.Attribute) or expr.func.attr != op:
                raise ValueError("Executed SDK call order differs from its Python label")
            if op in READS:
                continue
            if op not in MOTIONS or step not in motions:
                raise ValueError("Missing native motion receipt")
            request, reply, digest = motions.pop(step)
            result = reply["result"]
            nxt = reply["native_state_version"]
            if (not reply.get("ok") or request["operation"] != op or nxt <= step
                    or result["steps"] != nxt - step or reply["status"]["step"] != nxt):
                raise ValueError("Native receipt disagrees with operation or physics steps")
            target = ast.literal_eval(expr.args[0])
            args = request["arguments"]
            if op == "goto":
                actual = [row[3] for row in args["pose"][:3]]
                if list(target) != actual:
                    raise ValueError("Native waypoint differs from public code")
            elif op == "gripper" and args["opening"] != float(target == "open"):
                raise ValueError("Native grip command differs from public code")
            elif op == "wait" and args["n"] != target:
                raise ValueError("Native wait differs from public code")
            stopped = bool(call.get("stop")) and bool(result.get("over"))
            warning = any(result.get(k) for k in ("blocked", "stretched", "jammed", "gave_way"))
            if op == "goto" and not stopped:
                warning |= result.get("reached") is not True
            call["feedback"] = dict(ok=not warning, blocked=bool(result.get("blocked")),
                                    observation_required=warning, receipt_sha256=digest)
            step = nxt
        if step != cell["step_after"]:
            raise ValueError("Native command receipts do not span the recorded code turn")
    if motions:
        raise ValueError("Unpaired native motion receipts")
    return cells
