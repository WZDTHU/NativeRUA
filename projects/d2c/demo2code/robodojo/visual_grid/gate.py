#!/usr/bin/env python3
"""RoboDojo Visual-Grid.0 Automated Quality Gate (zero-compromise)."""
import argparse, ast, json, re, sys
from pathlib import Path
from collections import Counter

sys.path[:0] = [
    str(Path(__file__).resolve().parents[4]),
    str(Path(__file__).resolve().parents[5] / "src"),
]
try:
    from demo2code.integrity import check_sequence
except Exception:
    check_sequence = None

STEP_LIM = {
    "organize_table": 1000, "pack_objects_into_box": 1300, "fill_egg_holder": 700,
    "hang_mugs": 800, "store_tools_in_toolbox": 900, "deposit_coin": 300,
    "store_laptop_and_headphones": 800, "plug_in_charger": 400, "make_toast": 1400,
    "fill_pen_holder": 1100, "imitate_sorting_sequence": 1600, "play_stacking_toy": 1200,
    "pick_from_conveyor_by_image": 700, "sort_nesting_dolls_by_size": 1050,
    "insert_tubes": 500, "fasten_screws": 1900, "swap_blocks": 700, "insert_key": 300,
    "fold_clothes": 500, "arrange_largest_number": 1050, "pour_liquid_into_cup": 400,
    "classify_objects_by_language": 1100, "build_tower": 1050, "put_bottles_into_dustbin": 700,
    "pour_balls_into_vase": 600, "classify_objects": 1100, "solve_equation": 300,
    "general_pickup": 200, "play_tic_tac_toe": 1100, "stack_bowls": 800,
    "match_and_pick_from_conveyor": 700, "swap_T": 400, "push_T": 600,
    "play_Xylophone": 500, "sweep_blocks": 1000, "align_blocks": 200,
    "pour_by_language": 800, "cover_blocks": 800, "make_kong": 600,
    "stack_blocks": 550, "stack_blocks_by_language": 400, "press_by_number": 700,
}
TIER_S_BASE = {
    "organize_table", "pack_objects_into_box", "fill_egg_holder", "hang_mugs",
    "store_tools_in_toolbox", "deposit_coin", "store_laptop_and_headphones",
    "plug_in_charger", "make_toast", "fill_pen_holder", "imitate_sorting_sequence",
    "play_stacking_toy", "pick_from_conveyor_by_image",
}

FORBIDDEN_HSV = re.compile(
    r"COLOR_(?:RGB|BGR)2HSV|cv2\.inRange|\bhsv\b|connectedComponents|findContours|make_bev", re.I
)
FORBIDDEN_PRIV = re.compile(
    r"Train_Layout|Eval_Layout|layout_id|ground_truth|oracle_|category_idx|_priv", re.I
)
GRID_OR_MEASURE = re.compile(r"look\([^)]*(?:grid\s*=\s*True|crop\s*=)|robot\.measure\(|robot\.to_world\(")
UV_PAIR = re.compile(r"\(\s*(\d{2,3})\s*,\s*(\d{2,3})\s*\)")
HARD_MAGIC_GOTO = re.compile(r"robot\.goto\(\s*[\"'](?:left|right)[\"']\s*,\s*\(\s*-?\d+\.\d+\s*,\s*-?\d+\.\d+")

def base_task_of(task: str) -> str:
    return task[:-7] if task.endswith("_random") else task

def check_record(record_dir: Path, task: str) -> dict:
    bt = base_task_of(task)
    step_lim = STEP_LIM.get(bt, 1600)
    is_tier_s = bt in TIER_S_BASE
    reasons = []
    res_p = record_dir / "result.json"
    cells_p = record_dir / "cells.jsonl"
    if not res_p.exists() or not cells_p.exists():
        return {"verdict": "REJECT", "reasons": ["missing_result_or_cells"]}

    res = json.loads(res_p.read_text())
    cells = [json.loads(l) for l in cells_p.read_text().splitlines() if l.strip()]

    if res.get("success") is not True or float(res.get("score", 0)) < 1.0:
        reasons.append("not_full_success")
    if check_sequence is not None:
        try:
            check_sequence(record_dir)
        except Exception as e:
            reasons.append(f"check_sequence_fail({type(e).__name__})")

    final_step = max((int(c.get("step_after", 0)) for c in cells), default=999999)
    if final_step > step_lim:
        reasons.append(f"over_step_lim({final_step}>{step_lim})")

    n_turns = len(cells)
    if not (2 <= n_turns <= 22):
        reasons.append(f"bad_turns({n_turns})")

    all_code = "\n".join(str(c.get("code", "")) for c in cells)
    total_bytes = len(all_code.encode("utf-8"))
    max_turn_bytes = max((len(str(c.get("code", "")).encode("utf-8")) for c in cells), default=0)
    max_total = 20000 if is_tier_s else 15000
    if max_turn_bytes > 3500:
        reasons.append(f"single_turn_too_long({max_turn_bytes}B>3500B)")
    if total_bytes > max_total:
        reasons.append(f"total_code_too_long({total_bytes}B>{max_total}B)")

    if FORBIDDEN_HSV.search(all_code):
        reasons.append("contains_forbidden_hsv_or_cv_mask")
    if FORBIDDEN_PRIV.search(all_code):
        reasons.append("contains_privileged_leak_keyword")
    if not GRID_OR_MEASURE.search(all_code):
        reasons.append("missing_visual_grid_or_measure")
    if HARD_MAGIC_GOTO.search(all_code):
        reasons.append("hardcoded_3d_magic_goto")

    active_turns, consec_zero, max_consec_zero, bug_turns, phys_err_turns = 0, 0, 0, 0, 0
    for i, c in enumerate(cells, 1):
        code = str(c.get("code", ""))
        try:
            ast.parse(code)
        except SyntaxError:
            bug_turns += 1
        err = str(c.get("error") or "")
        if err and not (i == n_turns and err.startswith("EpisodeOver:")):
            if any(k in err for k in ("SyntaxError", "NameError", "TypeError", "IndexError", "AttributeError")):
                bug_turns += 1
            else:
                phys_err_turns += 1
        if int(c.get("step_after", 0)) > int(c.get("step_before", 0)):
            active_turns += 1
            consec_zero = 0
        else:
            consec_zero += 1
            max_consec_zero = max(max_consec_zero, consec_zero)

    if bug_turns > 0:
        reasons.append(f"python_bug_turns({bug_turns})")
    if active_turns / max(1, n_turns - 1) < 0.70:
        reasons.append(f"low_action_ratio({active_turns}/{n_turns})")
    if max_consec_zero >= 2:
        reasons.append(f"consec_zero_step({max_consec_zero})")

    cot_file = record_dir / "cot_turns.json"
    if cot_file.exists():
        cots = json.loads(cot_file.read_text())
        if len(cots) != len(cells):
            reasons.append(f"cot_len_mismatch({len(cots)}!={len(cells)})")
        for turn_i, (c, cot) in enumerate(zip(cells, cots), 1):
            cot_txt = str(cot or "")
            if not (60 <= len(cot_txt.split()) <= 350 or 120 <= len(cot_txt) <= 700):
                reasons.append(f"t{turn_i}_cot_len_out_of_range")
            if FORBIDDEN_PRIV.search(cot_txt):
                reasons.append(f"t{turn_i}_cot_priv_leak")
            code_uvs = set(UV_PAIR.findall(str(c.get("code", ""))))
            cot_uvs = set(UV_PAIR.findall(cot_txt))
            if code_uvs and not code_uvs.issubset(cot_uvs):
                reasons.append(f"t{turn_i}_cot_uv_mismatch")

    if not reasons:
        verdict = "VGrid-S" if phys_err_turns == 0 else ("VGrid-A" if phys_err_turns <= 2 else "REJECT")
    else:
        verdict = "REJECT"
    return {
        "verdict": verdict, "turns": n_turns, "final_step": final_step, "step_lim": step_lim,
        "max_turn_bytes": max_turn_bytes, "total_bytes": total_bytes, "reasons": reasons,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task_dir", type=Path)
    ap.add_argument("--task", default=None)
    args = ap.parse_args()
    task = args.task or args.task_dir.name
    recs = sorted(args.task_dir.glob("*/records/*"))
    vc = Counter()
    rc = Counter()
    for rd in recs:
        if not rd.is_dir(): continue
        out = check_record(rd, task)
        vc[out["verdict"]] += 1
        for r in out["reasons"]:
            rc[r.split("(")[0]] += 1
    print(f"Task={task} | TotalRecords={sum(vc.values())} | Verdicts={dict(vc)} | TopRejects={dict(rc.most_common(6))}")

if __name__ == "__main__":
    main()
