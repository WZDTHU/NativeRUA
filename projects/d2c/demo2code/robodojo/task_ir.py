"""Stage 2: Rich Bimanual Task IR & Primitive Segmentation for RoboDojo (<= 15 Turns).

Supports all 6 RoboDojo manipulation archetypes + Co-located Cyclic Action Merging:
  1. `pick_and_place`: Table grasp -> carry -> release -> retreat
  2. `bimanual_handover`: Arm A holds -> Arm B grasps near Arm A -> Arm A opens -> Arm B operates
  3. `bimanual_hold_and_operate`: Arm A holds object steady while Arm B performs operations
  4. `pour_or_rotate`: Grasp followed by large orientation change (Δroll/Δpitch >= 20 deg)
  5. `poker_contact`: In-air finger-close poker or open-hand vertical Z-dips onto buttons/keys
  6. `compound_stages`: Co-located cyclic actions (e.g. `fasten_screws`) or excess stages merged so
     every trajectory has at most `MAX_STAGES = 14` stages (`<= 15` total turns, strictly `< 30`).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from projects.d2c.demo2code.compile import simplify
from .grounding import link6_to_nativerua_pose, project_to_head_pixel

MAX_STAGES = 14  # Total turns = 1 (survey_and_measure) + len(stages) <= 15 (strictly < 30)


def extract_trajectory_kinematics(state_16d: np.ndarray) -> dict[str, Any]:
    """Convert [T, 16] native state array into per-arm grasp points, angles, and gripper values."""
    T = state_16d.shape[0]
    out = {
        "T": T,
        "left": {"xyz": np.zeros((T, 3)), "pyr": np.zeros((T, 3)), "g": state_16d[:, 7].astype(float)},
        "right": {"xyz": np.zeros((T, 3)), "pyr": np.zeros((T, 3)), "g": state_16d[:, 15].astype(float)},
    }
    for t in range(T):
        l_xyz, l_pyr = link6_to_nativerua_pose(state_16d[t, 0:7])
        r_xyz, r_pyr = link6_to_nativerua_pose(state_16d[t, 8:15])
        out["left"]["xyz"][t] = l_xyz
        out["left"]["pyr"][t] = l_pyr
        out["right"]["xyz"][t] = r_xyz
        out["right"]["pyr"][t] = r_pyr
    return out


def _is_near_home(xyz: tuple[float, float, float] | np.ndarray, arm: str, tol: float = 0.06) -> bool:
    home = np.array([-0.300, -0.207, 0.922] if arm == "left" else [0.300, -0.207, 0.922])
    return float(np.linalg.norm(np.asarray(xyz) - home)) <= tol


def detect_gripper_events(kin: dict[str, Any], threshold: float = 0.76) -> list[dict[str, Any]]:
    """Detect chronologically ordered gripper close/open events and classify their physical context."""
    events = []
    T = kin["T"]
    for arm in ("left", "right"):
        other = "right" if arm == "left" else "left"
        g = kin[arm]["g"]
        is_closed = g < threshold
        transitions = np.where(np.diff(is_closed.astype(int)) != 0)[0]
        for idx in transitions:
            t_ev = int(idx + 1)
            kind = "close" if (not is_closed[idx] and is_closed[idx + 1]) else "open"
            settle_t = min(T - 1, int(idx + 12))
            g_settled = (
                float(np.min(g[t_ev : min(T, t_ev + 16)]))
                if kind == "close"
                else float(np.max(g[t_ev : min(T, t_ev + 16)]))
            )
            xyz = tuple(round(float(v), 3) for v in kin[arm]["xyz"][t_ev])
            pyr = tuple(int(round(float(v))) for v in kin[arm]["pyr"][t_ev])
            other_xyz = kin[other]["xyz"][t_ev]
            other_closed = bool(kin[other]["g"][t_ev] < threshold)
            inter_arm_dist = float(np.linalg.norm(np.asarray(xyz) - other_xyz))

            subtype = "normal"
            if kind == "close":
                if other_closed and inter_arm_dist <= 0.16:
                    subtype = "handover_grasp"
                elif _is_near_home(xyz, arm) or (g_settled < 0.075 and xyz[2] >= 0.865 and inter_arm_dist > 0.16):
                    subtype = "in_air_poker"
                else:
                    subtype = "object_grasp"

            events.append({
                "t": t_ev,
                "settle_t": settle_t,
                "arm": arm,
                "kind": kind,
                "subtype": subtype,
                "xyz": xyz,
                "pyr": pyr,
                "g_after": g_settled,
                "inter_arm_dist": round(inter_arm_dist, 3),
            })

    events.sort(key=lambda e: (e["t"], 0 if e["kind"] == "close" else 1))
    filtered = []
    for ev in events:
        if filtered and filtered[-1]["arm"] == ev["arm"] and abs(ev["t"] - filtered[-1]["t"]) < 5:
            if filtered[-1]["kind"] != ev["kind"]:
                filtered.pop()
            continue
        filtered.append(ev)
    return filtered


def detect_contact_dips(kin: dict[str, Any], arm: str, t_start: int, t_end: int) -> list[int]:
    """Detect local Z minima (button presses, xylophone strikes, table contacts) in [t_start, t_end]."""
    if t_end - t_start < 6:
        return []
    z = kin[arm]["xyz"][t_start : t_end + 1, 2]
    dips = []
    win = 5
    for i in range(win, len(z) - win):
        local_min = np.min(z[i - win : i + win + 1])
        if z[i] == local_min and z[i] <= 0.845:
            before_max = np.max(z[max(0, i - 15) : i])
            after_max = np.max(z[i + 1 : min(len(z), i + 16)])
            if min(before_max, after_max) - z[i] >= 0.012:
                if not dips or (t_start + i - dips[-1]) >= 8:
                    dips.append(t_start + i)
    return dips


def simplify_arm_segment(
    kin: dict[str, Any],
    arm: str,
    t_start: int,
    t_end: int,
    pos_tol: float = 0.010,
    ang_tol: float = 6.0,
    max_waypoints: int = 5,
) -> list[int]:
    """Return keyframe indices in [t_start, t_end] preserving Z peaks, Z dips, rotation peaks, and endpoints."""
    if t_end <= t_start:
        return [t_start]
    n = t_end - t_start + 1
    if n <= 2:
        return [t_start, t_end] if t_end > t_start else [t_start]

    poses = np.zeros((n, 7), dtype=float)
    poses[:, 0] = np.arange(t_start, t_end + 1, dtype=float) * 0.04
    poses[:, 1:4] = kin[arm]["xyz"][t_start : t_end + 1]
    pyr_seg = kin[arm]["pyr"][t_start : t_end + 1].copy()
    poses[:, 4:7] = pyr_seg
    chosen_rel = set(simplify(poses, position_tolerance=pos_tol, angle_tolerance=ang_tol))

    z_vals = poses[:, 3]
    z_max_rel = int(np.argmax(z_vals))
    if z_vals[z_max_rel] - max(z_vals[0], z_vals[-1]) >= 0.02:
        chosen_rel.add(z_max_rel)

    z_min_rel = int(np.argmin(z_vals))
    if min(z_vals[0], z_vals[-1]) - z_vals[z_min_rel] >= 0.012:
        chosen_rel.add(z_min_rel)

    dips = detect_contact_dips(kin, arm, t_start, t_end)
    for d in dips:
        chosen_rel.add(d - t_start)

    ang_dev = np.max(np.abs(pyr_seg - pyr_seg[0]), axis=1)
    ang_max_rel = int(np.argmax(ang_dev))
    if float(ang_dev[ang_max_rel]) >= 20.0:
        chosen_rel.add(ang_max_rel)

    ordered = sorted(chosen_rel)
    if len(ordered) > max_waypoints:
        must_keep = {0, len(poses) - 1, z_max_rel, z_min_rel} | {d - t_start for d in dips[:3]}
        if float(ang_dev[ang_max_rel]) >= 20.0:
            must_keep.add(ang_max_rel)
        if len(must_keep) >= max_waypoints:
            ordered = sorted(must_keep)[: max_waypoints - 1] + [len(poses) - 1]
        else:
            middle = [i for i in ordered if i not in must_keep]
            rem = max_waypoints - len(must_keep)
            step = max(1, len(middle) // max(1, rem))
            ordered = sorted(must_keep | set(middle[::step][:rem]))

    final_frames = [t_start + ordered[0]]
    for r_idx in ordered[1:]:
        f_idx = t_start + r_idx
        prev = final_frames[-1]
        dist = float(np.linalg.norm(kin[arm]["xyz"][f_idx] - kin[arm]["xyz"][prev]))
        ang = float(np.max(np.abs(kin[arm]["pyr"][f_idx] - kin[arm]["pyr"][prev])))
        if dist >= 0.008 or ang >= 4.0 or f_idx == t_end:
            final_frames.append(f_idx)
    if final_frames[-1] != t_end:
        final_frames.append(t_end)
    return final_frames


def extract_visual_anchors(kin: dict[str, Any], events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract genuine table/object visual anchors (excluding in-air finger closes & mid-air handovers)."""
    anchors = []
    for ev in events:
        if ev["kind"] == "close" and ev["subtype"] == "object_grasp":
            anchors.append({
                "arm": ev["arm"],
                "t": ev["t"],
                "kind": "object_grasp",
                "xyz": ev["xyz"],
                "pyr": ev["pyr"],
                "uv": project_to_head_pixel(ev["xyz"]),
            })
    if not anchors:
        for arm in ("left", "right"):
            dips = detect_contact_dips(kin, arm, 0, kin["T"] - 1)
            for d in dips[:3]:
                xyz = tuple(round(float(v), 3) for v in kin[arm]["xyz"][d])
                pyr = tuple(int(round(float(v))) for v in kin[arm]["pyr"][d])
                anchors.append({
                    "arm": arm,
                    "t": d,
                    "kind": "contact_dip",
                    "xyz": xyz,
                    "pyr": pyr,
                    "uv": project_to_head_pixel(xyz),
                })
    if not anchors:
        l_path = float(np.sum(np.linalg.norm(np.diff(kin["left"]["xyz"], axis=0), axis=1)))
        r_path = float(np.sum(np.linalg.norm(np.diff(kin["right"]["xyz"], axis=0), axis=1)))
        arm = "left" if l_path >= r_path else "right"
        min_z_t = int(np.argmin(kin[arm]["xyz"][:, 2]))
        xyz = tuple(round(float(v), 3) for v in kin[arm]["xyz"][min_z_t])
        pyr = tuple(int(round(float(v))) for v in kin[arm]["pyr"][min_z_t])
        anchors.append({
            "arm": arm,
            "t": min_z_t,
            "kind": "min_z_contact",
            "xyz": xyz,
            "pyr": pyr,
            "uv": project_to_head_pixel(xyz),
        })
    return anchors


def _compress_stages_to_budget(stages: list[dict[str, Any]], max_stages: int = MAX_STAGES) -> list[dict[str, Any]]:
    """Merge co-located cyclic stages (e.g. fasten_screws) and cap total stages at `max_stages`."""
    if len(stages) <= 1:
        return stages

    # Pass 1: Merge consecutive co-located pick_and_place stages on the same arm (distance <= 3.0cm, e.g. ratchet turns)
    merged: list[dict[str, Any]] = []
    for st in stages:
        if (
            merged
            and st["kind"] == "pick_and_place"
            and merged[-1]["arm"] == st["arm"]
            and merged[-1]["kind"] in ("pick_and_place", "compound")
        ):
            prev_last = merged[-1]["sub_stages"][-1] if merged[-1]["kind"] == "compound" else merged[-1]
            prev_count = len(merged[-1]["sub_stages"]) if merged[-1]["kind"] == "compound" else 1
            if prev_last["kind"] == "pick_and_place" and prev_count < 4:
                dist = float(np.linalg.norm(np.asarray(st["close_event"]["xyz"]) - np.asarray(prev_last["close_event"]["xyz"])))
                if dist <= 0.032:
                    subs = (merged[-1]["sub_stages"] if merged[-1]["kind"] == "compound" else [merged[-1]]) + [st]
                    merged[-1] = {
                        "name": f"stage_{len(merged)}_{st['arm']}_cyclic_batch",
                        "kind": "compound",
                        "arm": st["arm"],
                        "t_start": subs[0]["t_start"],
                        "t_end": subs[-1]["t_end"],
                        "sub_stages": subs,
                    }
                    continue
        merged.append(st)

    # Pass 2: If still > max_stages, merge shortest adjacent pair until len(merged) <= max_stages
    while len(merged) > max_stages:
        best_idx = 0
        best_span = 10**9
        for idx in range(len(merged) - 1):
            span = merged[idx + 1]["t_end"] - merged[idx]["t_start"]
            # Prefer merging stages on the same arm
            penalty = 0 if merged[idx]["arm"] == merged[idx + 1]["arm"] else 200
            if span + penalty < best_span:
                best_span = span + penalty
                best_idx = idx
        a, b = merged[best_idx], merged[best_idx + 1]
        subs_a = a["sub_stages"] if a["kind"] == "compound" else [a]
        subs_b = b["sub_stages"] if b["kind"] == "compound" else [b]
        subs = subs_a + subs_b
        combined = {
            "name": f"stage_{best_idx + 1}_{a['arm']}_compound",
            "kind": "compound",
            "arm": a["arm"],
            "t_start": subs[0]["t_start"],
            "t_end": subs[-1]["t_end"],
            "sub_stages": subs,
        }
        merged = merged[:best_idx] + [combined] + merged[best_idx + 2 :]

    for idx, st in enumerate(merged, 1):
        suffix = st["name"].split("_", 2)[-1] if "_" in st["name"] else st["kind"]
        st["name"] = f"stage_{idx}_{suffix}"
    return merged


def segment_into_stages(kin: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Segment any dual-arm RoboDojo demonstration into a rich Bimanual Task IR (<= 14 stages)."""
    T = kin["T"]
    events = detect_gripper_events(kin)
    anchors = extract_visual_anchors(kin, events)

    stages: list[dict[str, Any]] = []
    if events:
        cursor = 0
        i = 0
        consumed: set[int] = set()
        while i < len(events):
            if i in consumed:
                i += 1
                continue
            ev = events[i]
            if ev["kind"] == "close" and ev["subtype"] == "in_air_poker":
                open_idx = next(
                    (j for j in range(i + 1, len(events)) if j not in consumed and events[j]["arm"] == ev["arm"] and events[j]["kind"] == "open"),
                    None,
                )
                if open_idx is not None:
                    consumed.add(open_idx)
                    ev_open = events[open_idx]
                    t_end = min(ev_open["settle_t"] + 8, T - 1)
                    stages.append({
                        "name": f"stage_{len(stages) + 1}_{ev['arm']}_poker_contact",
                        "kind": "poker_contact",
                        "arm": ev["arm"],
                        "t_start": min(cursor, ev["t"]),
                        "t_close": ev["t"],
                        "t_open": ev_open["t"],
                        "t_end": t_end,
                        "close_event": ev,
                        "open_event": ev_open,
                    })
                    cursor = t_end
                    i += 1
                    continue

            if (
                ev["kind"] == "close"
                and i + 1 < len(events)
                and (i + 1) not in consumed
                and events[i + 1]["arm"] == ev["arm"]
                and events[i + 1]["kind"] == "open"
            ):
                ev_open = events[i + 1]
                next_ev_t = events[i + 2]["t"] if i + 2 < len(events) else T - 1
                t_end = min(ev_open["settle_t"] + 10, max(ev_open["t"] + 1, next_ev_t - 3), T - 1)
                stage_kind = "poker_contact" if ev["subtype"] == "in_air_poker" else "pick_and_place"
                stages.append({
                    "name": f"stage_{len(stages) + 1}_{ev['arm']}_{stage_kind}",
                    "kind": stage_kind,
                    "arm": ev["arm"],
                    "t_start": cursor,
                    "t_close": ev["t"],
                    "t_open": ev_open["t"],
                    "t_end": t_end,
                    "close_event": ev,
                    "open_event": ev_open,
                })
                cursor = t_end
                i += 2
                continue

            if (
                ev["kind"] == "close"
                and i + 2 < len(events)
                and events[i + 1]["kind"] == "close"
                and events[i + 1]["arm"] != ev["arm"]
                and events[i + 1]["subtype"] == "handover_grasp"
                and events[i + 2]["kind"] == "open"
                and events[i + 2]["arm"] == ev["arm"]
            ):
                ev_recv = events[i + 1]
                ev_rel = events[i + 2]
                next_ev_t = events[i + 3]["t"] if i + 3 < len(events) else T - 1
                t_end = min(ev_rel["settle_t"] + 10, max(ev_rel["t"] + 1, next_ev_t - 3), T - 1)
                stages.append({
                    "name": f"stage_{len(stages) + 1}_{ev['arm']}_to_{ev_recv['arm']}_handover",
                    "kind": "bimanual_handover",
                    "arm": ev["arm"],
                    "receiver_arm": ev_recv["arm"],
                    "t_start": cursor,
                    "t_close_giver": ev["t"],
                    "t_close_receiver": ev_recv["t"],
                    "t_open_giver": ev_rel["t"],
                    "t_end": t_end,
                    "giver_close": ev,
                    "receiver_close": ev_recv,
                    "giver_open": ev_rel,
                })
                cursor = t_end
                i += 3
                continue

            next_ev_t = events[i + 1]["t"] if i + 1 < len(events) else T - 1
            span_after = next_ev_t - ev["t"]
            if i + 1 == len(events) and span_after > 35:
                t_mid = min(ev["settle_t"] + 12, ev["t"] + span_after // 3)
                stages.append({
                    "name": f"stage_{len(stages) + 1}_{ev['arm']}_{ev['kind']}",
                    "kind": f"single_{ev['kind']}",
                    "arm": ev["arm"],
                    "t_start": cursor,
                    "t_event": ev["t"],
                    "t_end": t_mid,
                    "event": ev,
                })
                stages.append({
                    "name": f"stage_{len(stages) + 1}_{ev['arm']}_manipulate_or_pour",
                    "kind": "free_motion",
                    "arm": ev["arm"],
                    "t_start": t_mid,
                    "t_end": T - 1,
                })
                cursor = T - 1
                i += 1
            else:
                t_end = max(ev["t"] + 1, next_ev_t - 4) if i + 1 < len(events) else T - 1
                t_end = min(t_end, ev["settle_t"] + 35, T - 1)
                stages.append({
                    "name": f"stage_{len(stages) + 1}_{ev['arm']}_{ev['kind']}",
                    "kind": f"single_{ev['kind']}",
                    "arm": ev["arm"],
                    "t_start": cursor,
                    "t_event": ev["t"],
                    "t_end": t_end,
                    "event": ev,
                })
                cursor = t_end
                i += 1

        if cursor < T - 5:
            l_path = float(np.sum(np.linalg.norm(np.diff(kin["left"]["xyz"][cursor:], axis=0), axis=1)))
            r_path = float(np.sum(np.linalg.norm(np.diff(kin["right"]["xyz"][cursor:], axis=0), axis=1)))
            if max(l_path, r_path) >= 0.025:
                active_arm = "left" if l_path >= r_path else "right"
                stages.append({
                    "name": f"stage_{len(stages) + 1}_{active_arm}_finalize",
                    "kind": "free_motion",
                    "arm": active_arm,
                    "t_start": cursor,
                    "t_end": T - 1,
                })
    else:
        l_path = float(np.sum(np.linalg.norm(np.diff(kin["left"]["xyz"], axis=0), axis=1)))
        r_path = float(np.sum(np.linalg.norm(np.diff(kin["right"]["xyz"], axis=0), axis=1)))
        active_arm = "left" if l_path >= r_path else "right"
        mid_t = T // 2
        stages.append({
            "name": f"stage_1_{active_arm}_contact_motion",
            "kind": "free_motion",
            "arm": active_arm,
            "t_start": 0,
            "t_end": mid_t,
        })
        stages.append({
            "name": f"stage_2_{active_arm}_complete_motion",
            "kind": "free_motion",
            "arm": active_arm,
            "t_start": mid_t,
            "t_end": T - 1,
        })

    if stages:
        stages[-1]["t_end"] = T - 1
    stages = _compress_stages_to_budget(stages, max_stages=MAX_STAGES)
    return stages, anchors
