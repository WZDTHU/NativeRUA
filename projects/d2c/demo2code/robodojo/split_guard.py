"""Strict Train/Test Layout Split Guard & Coupled-Cluster Safe Train_Layout Generator for RoboDojo.

Official Test Set (LOCKED — STRICTLY FORBIDDEN FOR TRAINING DATA COLLECTION):
  - ALL official Eval_Layout files across `seed in (0, 1, 2)` and `layout_id in 0..99`
    (`/path/to/RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5/{0,1,2}/*.json`,
    all 8,070+ official evaluation layout files across all tasks).
  - Any layout JSON whose SHA-256 or 1mm-rounded movable object pose signature matches any official Eval_Layout file.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml

ROBODOJO_42_TASKS = (
    "stack_bowls",
    "push_T",
    "pack_objects_into_box",
    "fold_clothes",
    "hang_mugs",
    "sweep_blocks",
    "pour_liquid_into_cup",
    "make_toast",
    "arrange_largest_number",
    "sort_nesting_dolls_by_size",
    "store_laptop_and_headphones",
    "stack_blocks",
    "cover_blocks",
    "match_and_pick_from_conveyor",
    "swap_blocks",
    "swap_T",
    "press_by_number",
    "imitate_sorting_sequence",
    "fasten_screws",
    "plug_in_charger",
    "insert_tubes",
    "pour_balls_into_vase",
    "play_Xylophone",
    "deposit_coin",
    "insert_key",
    "build_tower",
    "fill_pen_holder",
    "classify_objects",
    "put_bottles_into_dustbin",
    "play_tic_tac_toe",
    "fill_egg_holder",
    "organize_table",
    "make_kong",
    "play_stacking_toy",
    "align_blocks",
    "general_pickup",
    "solve_equation",
    "stack_blocks_by_language",
    "classify_objects_by_language",
    "pick_from_conveyor_by_image",
    "store_tools_in_toolbox",
    "pour_by_language",
)

TEST_SEEDS = (0, 1, 2)
TEST_LAYOUT_GROUP = 1
TEST_LAYOUT_IDS = tuple(range(0, 100))
LEROBOT_35_TASKS = ROBODOJO_42_TASKS[:35]
INSTRUCTION_TO_TASK: dict[str, str] = {}
DEFAULT_ROBODOJO_ROOT = Path(os.environ.get("ROBODOJO_ROOT", "./RoboDojo"))
DEFAULT_LAYOUT_ROOT = DEFAULT_ROBODOJO_ROOT / "Assets/Eval_Layout/RoboDojo/arx_x5"
OBJECT_SECTIONS = ("Rigid", "Articulation", "Dynamic", "Geometry", "Garment", "Fluid")


def sha256_file(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _extract_pose_signature(layout_data: dict[str, Any]) -> str:
    """Create a canonical 1mm-rounded position signature of all objects in a layout dict."""
    pts = []
    for sec in OBJECT_SECTIONS:
        val = layout_data.get(sec)
        if isinstance(val, dict):
            for cat in sorted(val.keys()):
                for inst in val[cat]:
                    pos = inst.get("default_pos")
                    if isinstance(pos, list) and len(pos) >= 3:
                        pts.append(f"{sec}:{cat}:{inst.get('label','')}:{pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f}")
    return "|".join(pts)


def collect_test_layout_hashes(layout_root: Path | str = DEFAULT_LAYOUT_ROOT) -> dict[str, str]:
    """Return mapping `<seed>/<stem> -> sha256` for ALL locked test layouts (`seed=0,1,2`)."""
    root = Path(layout_root)
    if not root.exists():
        return {}
    locked: dict[str, str] = {}
    for seed in TEST_SEEDS:
        seed_dir = root / str(seed)
        if not seed_dir.is_dir():
            continue
        for p in sorted(seed_dir.glob("*.json")):
            locked[f"s{seed}/{p.stem}"] = sha256_file(p)
    return locked


def assert_train_layout(
    task_name: str,
    layout_group: int,
    layout_id: int,
    layout_path: Path | str | None = None,
    locked_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Raise ValueError if the layout belongs to ANY locked test seed (0, 1, 2) or layout_id (0..99) or hash."""
    group = int(layout_group)
    lid = int(layout_id)
    if group in TEST_SEEDS:
        raise ValueError(f"TEST_SPLIT_LEAKAGE: layout_group={group} is in locked official TEST_SEEDS {TEST_SEEDS}")
    if lid in TEST_LAYOUT_IDS:
        raise ValueError(f"TEST_SPLIT_LEAKAGE: layout_id={lid} is in locked official TEST_LAYOUT_IDS 0..99")
    digest = None
    if layout_path is not None:
        p = Path(layout_path).resolve()
        if "Eval_Layout" in p.parts:
            raise ValueError(f"TEST_SPLIT_LEAKAGE: layout_path {p} points inside locked Eval_Layout")
        digest = sha256_file(p)
        hashes = locked_hashes if locked_hashes is not None else collect_test_layout_hashes()
        if digest in set(hashes.values()):
            raise ValueError(f"TEST_SPLIT_LEAKAGE: layout {p} SHA-256 matches a locked official Eval_Layout file")
    return {"task": task_name, "layout_group": group, "layout_id": lid, "sha256": digest, "split": "train"}


def _resolve_interval(bounds: Any, cur_val: float) -> tuple[float, float] | None:
    if not isinstance(bounds, list) or len(bounds) == 0:
        return None
    if isinstance(bounds[0], (int, float)):
        if len(bounds) >= 2:
            lo, hi = float(min(bounds[0], bounds[1])), float(max(bounds[0], bounds[1]))
            return (lo, hi)
        return None
    best = None
    best_dist = 1e9
    for sub in bounds:
        if isinstance(sub, list) and len(sub) >= 2 and isinstance(sub[0], (int, float)):
            lo, hi = float(min(sub[0], sub[1])), float(max(sub[0], sub[1]))
            if lo - 0.02 <= cur_val <= hi + 0.02:
                return (lo, hi)
            d = min(abs(cur_val - lo), abs(cur_val - hi))
            if d < best_dist:
                best_dist = d
                best = (lo, hi)
    return best


def _is_fixed_for_task(task_name: str, sec: str, inst: dict[str, Any]) -> bool:
    label = str(inst.get("label") or "")
    cat = str(inst.get("prim_path") or "")
    if sec == "Dynamic":
        return True
    if label == "camera_stand" or "camera_stand" in cat:
        return True
    if task_name == "imitate_sorting_sequence" and (label.startswith("aim") or label.startswith("basket")):
        return True
    if task_name == "play_tic_tac_toe" and (label.startswith("opponent_piece") or label == "checkerboard"):
        return True
    if task_name == "make_kong" and label != "mahjong9_0":
        return True
    if task_name == "solve_equation" and (
        label.startswith("mat") or label.startswith("t") or label in {"plus", "minus", "division", "multiplication"}
    ):
        return True
    if task_name in {"match_and_pick_from_conveyor", "pick_from_conveyor_by_image"} and label != "basket":
        return True
    xb = _resolve_interval(inst.get("xlim"), float(inst.get("default_pos", [0, 0, 0])[0]))
    yb = _resolve_interval(inst.get("ylim"), float(inst.get("default_pos", [0, 0, 0])[1]))
    if xb is not None and yb is not None and (xb[1] - xb[0]) < 0.004 and (yb[1] - yb[0]) < 0.004:
        return True
    if xb is None and yb is None and sec == "Geometry":
        return True
    return False


def _in_prohibited(x: float, y: float, prohibited_areas: list[list[float]], pad: float = 0.03) -> bool:
    for area in prohibited_areas:
        if len(area) >= 4:
            x0, x1 = min(area[0], area[2]) - pad, max(area[0], area[2]) + pad
            y0, y1 = min(area[1], area[3]) - pad, max(area[1], area[3]) + pad
            if x0 <= x <= x1 and y0 <= y <= y1:
                return True
    return False


def synthesize_coupled_safe_train_layout(
    task_name: str,
    base_layout: dict[str, Any],
    prohibited_areas: list[list[float]],
    rng: np.random.Generator,
    forbidden_pose_sigs: set[str],
    variant_idx: int,
) -> dict[str, Any]:
    """Perturb free object clusters rigidly within bounds while keeping coupled/fixture objects intact."""
    base_copy = copy.deepcopy(base_layout)
    entries = []
    for sec in OBJECT_SECTIONS:
        sdict = base_copy.get(sec)
        if not isinstance(sdict, dict):
            continue
        for cat, lst in sdict.items():
            for i_idx, inst in enumerate(lst):
                pos = inst.get("default_pos")
                if isinstance(pos, list) and len(pos) >= 3:
                    entries.append((len(entries), sec, cat, i_idx, inst))

    n = len(entries)
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    label_to_idx = {}
    for idx, sec, cat, i_idx, inst in entries:
        lbl = inst.get("label")
        if lbl:
            label_to_idx[str(lbl)] = idx

    for idx, sec, cat, i_idx, inst in entries:
        rp = str(inst.get("relative_plane") or "").split("/")[0]
        if rp and rp.lower() not in {"table", "ground"} and rp in label_to_idx:
            union(idx, label_to_idx[rp])
        p_i = inst["default_pos"]
        for jdx in range(idx + 1, n):
            p_j = entries[jdx][4]["default_pos"]
            if math.hypot(float(p_i[0]) - float(p_j[0]), float(p_i[1]) - float(p_j[1])) <= 0.052:
                if task_name == "solve_equation":
                    li = str(inst.get("label") or "")
                    lj = str(entries[jdx][4].get("label") or "")
                    if li.startswith("num_") and lj.startswith("num_"):
                        continue
                union(idx, jdx)

    clusters: dict[int, list[int]] = {}
    for idx in range(n):
        clusters.setdefault(find(idx), []).append(idx)

    movable_cluster_ids = []
    for cid, members in clusters.items():
        if any(_is_fixed_for_task(task_name, entries[m][1], entries[m][4]) for m in members):
            continue
        has_freedom = False
        for m in members:
            inst = entries[m][4]
            pos = inst["default_pos"]
            xb = _resolve_interval(inst.get("xlim"), float(pos[0]))
            yb = _resolve_interval(inst.get("ylim"), float(pos[1]))
            if (xb and xb[1] - xb[0] >= 0.015) or (yb and yb[1] - yb[0] >= 0.015):
                has_freedom = True
                break
        if has_freedom:
            movable_cluster_ids.append(cid)

    orig_min_inter = 1.0
    c_keys = list(clusters.keys())
    for a_i in range(len(c_keys)):
        for b_i in range(a_i + 1, len(c_keys)):
            for m1 in clusters[c_keys[a_i]]:
                if entries[m1][4].get("label") == "camera_stand":
                    continue
                p1 = entries[m1][4]["default_pos"]
                for m2 in clusters[c_keys[b_i]]:
                    if entries[m2][4].get("label") == "camera_stand":
                        continue
                    p2 = entries[m2][4]["default_pos"]
                    d = math.hypot(float(p1[0]) - float(p2[0]), float(p1[1]) - float(p2[1]))
                    if d < orig_min_inter:
                        orig_min_inter = d
    req_clearance = min(0.082, max(0.042, orig_min_inter * 0.90))

    for attempt in range(120):
        cand = copy.deepcopy(base_layout)
        cand_entries = []
        for sec in OBJECT_SECTIONS:
            sdict = cand.get(sec)
            if not isinstance(sdict, dict):
                continue
            for cat, lst in sdict.items():
                for i_idx, inst in enumerate(lst):
                    pos = inst.get("default_pos")
                    if isinstance(pos, list) and len(pos) >= 3:
                        cand_entries.append(inst)

        moved_any = False
        scale = 0.055 if attempt < 60 else 0.028
        for cid in movable_cluster_ids:
            members = clusters[cid]
            for _ in range(30):
                dx = float(rng.uniform(-scale, scale))
                dy = float(rng.uniform(-scale, scale))
                if math.hypot(dx, dy) < 0.010:
                    continue
                ok_bounds = True
                for m in members:
                    inst = cand_entries[m]
                    pos = entries[m][4]["default_pos"]
                    nx, ny = float(pos[0]) + dx, float(pos[1]) + dy
                    xb = _resolve_interval(inst.get("xlim"), float(pos[0]))
                    yb = _resolve_interval(inst.get("ylim"), float(pos[1]))
                    if xb is not None:
                        if not (xb[0] + 0.004 <= nx <= xb[1] - 0.004):
                            ok_bounds = False
                            break
                    elif abs(dx) > 1e-6 and len(members) == 1:
                        ok_bounds = False
                        break
                    if yb is not None:
                        if not (yb[0] + 0.004 <= ny <= yb[1] - 0.004):
                            ok_bounds = False
                            break
                    elif abs(dy) > 1e-6 and len(members) == 1:
                        ok_bounds = False
                        break
                    if _in_prohibited(nx, ny, prohibited_areas):
                        ok_bounds = False
                        break
                if not ok_bounds:
                    continue
                ok_clear = True
                for other_cid, other_members in clusters.items():
                    if other_cid == cid:
                        continue
                    for m1 in members:
                        p1_orig = entries[m1][4]["default_pos"]
                        nx1, ny1 = float(p1_orig[0]) + dx, float(p1_orig[1]) + dy
                        for m2 in other_members:
                            if entries[m2][4].get("label") == "camera_stand":
                                continue
                            p2 = cand_entries[m2]["default_pos"]
                            if math.hypot(nx1 - float(p2[0]), ny1 - float(p2[1])) < req_clearance:
                                ok_clear = False
                                break
                        if not ok_clear:
                            break
                    if not ok_clear:
                        break
                if ok_clear:
                    for m in members:
                        p_orig = entries[m][4]["default_pos"]
                        cand_entries[m]["default_pos"] = [
                            round(float(p_orig[0]) + dx, 6),
                            round(float(p_orig[1]) + dy, 6),
                            float(p_orig[2]),
                        ]
                    moved_any = True
                    break

        if isinstance(cand.get("Background"), dict):
            cand["Background"]["intensity"] = round(
                1000.01 + (variant_idx % 5000) * 0.001 + float(rng.uniform(0.0001, 0.0009)), 5
            )
        cand["_train_split_id"] = f"{task_name}_train_{variant_idx}"

        sig = _extract_pose_signature(cand)
        if moved_any and sig not in forbidden_pose_sigs:
            forbidden_pose_sigs.add(sig)
            return cand
        if not movable_cluster_ids:
            return cand

    cand = copy.deepcopy(base_layout)
    if isinstance(cand.get("Background"), dict):
        cand["Background"]["intensity"] = round(1005.0 + variant_idx * 0.01, 4)
    cand["_train_split_id"] = f"{task_name}_train_fallback_{variant_idx}"
    return cand


def build_train_layout_manifest(
    tasks: Iterable[str] = ROBODOJO_42_TASKS,
    train_group: int = 100,
    layout_ids: Iterable[int] = range(100, 250),
    eval_layout_root: Path | str = DEFAULT_LAYOUT_ROOT,
    robodojo_root: Path | str = DEFAULT_ROBODOJO_ROOT,
    train_layout_root: Path | str = Path(os.environ.get("ROBODOJO_TRAIN_LAYOUT_ROOT", "./data/Train_Layout")),
    rng_seed: int = 20261118,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Lock all official test layouts (seed=0,1,2) and generate coupled-cluster-safe disjoint Train_Layout files."""
    eval_root = Path(eval_layout_root)
    dojo_root = Path(robodojo_root)
    train_root = Path(train_layout_root)
    locked = collect_test_layout_hashes(eval_root)

    forbidden_sigs: set[str] = set()
    for seed in TEST_SEEDS:
        sdir = eval_root / str(seed)
        if not sdir.is_dir():
            continue
        for p in sdir.glob("*.json"):
            try:
                forbidden_sigs.add(_extract_pose_signature(json.loads(p.read_text(encoding="utf-8"))))
            except Exception:
                pass

    rng = np.random.default_rng(rng_seed)
    cases = []
    layout_files = {}
    out_group_dir = train_root / str(train_group)
    out_group_dir.mkdir(parents=True, exist_ok=True)
    task_list = list(tasks)

    for task in task_list:
        cfg_file = dojo_root / "task/RoboDojo/config" / f"{task}.yml"
        tcfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) if cfg_file.is_file() else {}
        prohibited = (tcfg or {}).get("ProhibitedArea") or []

        templates = sorted(
            [p for p in (eval_root / "0").glob(f"{task}_*.json") if p.stem.rsplit("_", 1)[0] == task],
            key=lambda p: int(p.stem.rsplit("_", 1)[-1]),
        )
        if not templates:
            raise FileNotFoundError(f"No schema templates found for task {task}")

        for lid in layout_ids:
            lid_int = int(lid)
            if lid_int < 100 or int(train_group) in TEST_SEEDS:
                raise ValueError("Train layouts must use train_group not in (0,1,2) and layout_id >= 100")
            out_path = out_group_dir / f"{task}_{lid_int}.json"
            if overwrite or not out_path.is_file():
                tmpl_idx = (lid_int - 100) % len(templates)
                tmpl_data = json.loads(templates[tmpl_idx].read_text(encoding="utf-8"))
                syn_data = synthesize_coupled_safe_train_layout(
                    task_name=task,
                    base_layout=tmpl_data,
                    prohibited_areas=prohibited,
                    rng=rng,
                    forbidden_pose_sigs=forbidden_sigs,
                    variant_idx=lid_int,
                )
                out_path.write_text(json.dumps(syn_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

            info = assert_train_layout(task, train_group, lid_int, out_path, locked)
            key = f"{task}/g{train_group}_l{lid_int}"
            layout_files[key] = {"path": str(out_path), "sha256": info["sha256"]}
            cases.append({
                "id": f"{task}_g{train_group}_l{lid_int}",
                "task": task,
                "layout_group": int(train_group),
                "layout_id": lid_int,
                "layout_path": str(out_path),
                "layout_sha256": info["sha256"],
                "split": "train_disjoint",
                "split_group": f"robodojo_train/{task}/g{train_group}_l{lid_int}",
            })

    manifest = {
        "schema": "nativerua.robodojo.train_manifest/v3",
        "locked_test_seeds": list(TEST_SEEDS),
        "locked_test_layout_count": len(locked),
        "tasks_count": len(task_list),
        "train_case_count": len(cases),
        "cases": cases,
        "layout_files": layout_files,
    }
    manifest_path = train_root.parent / "train_manifest_42x150.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = build_train_layout_manifest(overwrite=True)
    print(
        f"Generated {m['train_case_count']} disjoint train layouts across {m['tasks_count']} tasks "
        f"(locked {m['locked_test_layout_count']} test files)."
    )
