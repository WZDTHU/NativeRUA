#!/usr/bin/env python3
"""Turn one round of online RL rollouts into guarded Dr.GRPO / GRPO / RLOO / Success samples.

Default settings align directly with Native-RUA Appendix F.1 & Table 9:
  - --mode drgrpo (default): mean-centered group advantage A_i = R_i - mean(R), without std division.
    (--mode grpo / rloo / success remain available as explicit opt-in modes.)
  - Zero-variance groups (all-0 or all-1) are dropped by default (--all1-pos-adv 0.0).
  - --min-neg-turn 1 (default): exempts Turn 0 (1st observation turn) from negative gradients,
    including on 1-turn failed episodes (no bypass when len(turns) <= min_neg_turn).
  - --neg-cap-scope task (default) or group: caps aggregate weighted negative advantage mass
    |sum(w * A_-)| <= neg_to_pos_cap * sum(w * A_+) per task (as used in training) or per group,
    and audits BOTH per-group and per-task positive/negative advantage totals in round_stats.json.
  - Records both raw_advantage (pre-guardrail) and advantage (post-clip / post-cap) per sample.
  - Optional --sft-anchor-jsonl mixes clean SFT anchor turns (marked is_sft_anchor=True) into
    samples.jsonl for synchronous SFT anchoring (--sft_anchor_weight > 0) in train_rl.py.
"""
import argparse
import collections
import gzip
import hashlib
import json
import random
import sys
from pathlib import Path


class _ResultJsonAdapter:
    """Default episode reader for rollout directories containing result.json + rl_turns/."""
    NAME = "result_json"
    RESULT = "result.json"
    EPISODE_KEYS = ("task", "init", "attempt", "status", "reward", "requests", "n_records", "end_turn", "advantage", "n_output_tokens")
    OUTCOME_METRICS = ("n_records", "n_output_tokens")

    @staticmethod
    def find_episodes(root: Path):
        for rf in sorted(Path(root).rglob("result.json")):
            base = {"task": None, "init": None, "attempt": None, "requests": None, "end_turn": None}
            try:
                rec = json.loads(rf.read_text())
                if not isinstance(rec, dict):
                    raise ValueError("result.json root must be an object")
                task, attempt = rec["task"], int(rec["attempt"])
                init = rec["init"]
                if not isinstance(task, str) or not isinstance(init, (int, str)) or isinstance(init, bool):
                    raise ValueError("task must be str and init int/str")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                yield rf.parent, {**base, "task": "_unreadable", "init": str(rf.parent), "attempt": 0, "valid": False,
                                  "reward": None, "error": f"unreadable result.json: {exc}"}
                continue
            valid = rec.get("valid") is True and isinstance(rec.get("reward"), (int, float)) and not isinstance(rec.get("reward"), bool)
            yield rf.parent, {**base, **{k: rec.get(k) for k in rec.get("report") or [] if isinstance(k, str)},
                              "task": task, "init": init, "attempt": attempt, "valid": valid,
                              "reward": float(rec["reward"]) if valid else None,
                              "requests": rec.get("requests") if isinstance(rec.get("requests"), int) else None,
                              "end_turn": rec.get("end_turn") if isinstance(rec.get("end_turn"), int) else None}

    @staticmethod
    def group_key(row) -> tuple:
        return (row["task"], row["init"])

    @staticmethod
    def group_name(gk) -> str:
        return f"{gk[0]}/{gk[1]}"

    @staticmethod
    def outcome_kind(row) -> str:
        return "solved" if row["reward_terminal"] == 1 else "failed"

    @staticmethod
    def post_success_turns(ep_dir: Path, n_turns: int):
        try:
            end = json.loads((Path(ep_dir) / "result.json").read_text()).get("end_turn")
        except (OSError, ValueError):
            return None
        if not isinstance(end, int) or isinstance(end, bool) or not 0 <= end < n_turns:
            return None
        return {"success_turn": end, "excluded": list(range(end + 1, n_turns)), "finish_kept": []}

    @staticmethod
    def episode_extras(turns) -> dict:
        n = 0
        for tp in turns:
            n += len(json.loads(gzip.decompress(tp.read_bytes())).get("output_token_ids") or [])
        return {"n_output_tokens": n}


def _episode_key(adapter, gk, attempt) -> str:
    return f"{adapter.group_name(gk)}/a{attempt}"


AD = _ResultJsonAdapter


def episode_rows(root: Path, policy_version: str):
    for ep, v in AD.find_episodes(root):
        turns = sorted((ep / "rl_turns").glob("turn_*.json.gz"))
        row = {**v, "episode_dir": str(ep), "n_records": len(turns)}
        if not v["valid"]:
            row["status"] = "invalid_infrastructure"
        elif row["requests"] is not None and row["requests"] != len(turns):
            row["status"] = "invalid_records"
        elif not turns:
            row["status"] = "invalid_records"
        else:
            versions = set()
            for tp in (turns[0], turns[-1]):
                versions.add(json.loads(gzip.decompress(tp.read_bytes())).get("policy_version"))
            row["status"] = "valid" if versions == {policy_version} else "invalid_version"
        row["reward"] = v["reward"] if row["status"] == "valid" else None
        row["reward_terminal"] = row["reward"]
        row.update(AD.episode_extras(turns))
        yield row


def _turn_tokens(turn_file: Path):
    """(prompt tokens, output tokens) of one rl_turns record."""
    rec = json.loads(gzip.decompress(turn_file.read_bytes()))
    return len(rec["prompt_token_ids"]), len(rec["output_token_ids"])


def _too_long(p_tok: int, o_tok: int, max_output: int, max_total: int) -> bool:
    return bool((max_output and o_tok > max_output) or (max_total and p_tok + o_tok > max_total))


def _apply_neg_cap(samples, cap: float, scope: str):
    """Enforce |sum(w * A_-)| <= cap * sum(w * A_+) per task or per group on RL samples."""
    if cap < 0:
        return {}
    buckets = collections.defaultdict(lambda: {"pos_wA": 0.0, "neg_wA": 0.0})
    for samp in samples:
        if samp.get("is_sft_anchor"):
            continue
        bkey = samp["group"][0] if scope == "task" else tuple(samp["group"])
        wa = float(samp["weight"]) * float(samp["advantage"])
        if samp["advantage"] > 0:
            buckets[bkey]["pos_wA"] += wa
        elif samp["advantage"] < 0:
            buckets[bkey]["neg_wA"] += wa

    scales = {}
    for bkey, agg in buckets.items():
        pos_wa = agg["pos_wA"]
        neg_wa = agg["neg_wA"]
        if neg_wa < 0.0:
            max_neg = cap * max(pos_wa, 0.0)
            if abs(neg_wa) > max_neg:
                scale = max_neg / max(abs(neg_wa), 1e-12)
                scales[bkey] = scale
                for samp in samples:
                    if samp.get("is_sft_anchor"):
                        continue
                    skey = samp["group"][0] if scope == "task" else tuple(samp["group"])
                    if skey == bkey and samp["advantage"] < 0:
                        samp["advantage"] = float(samp["advantage"]) * scale
    return scales


def _summarize_wa_balance(samples):
    """Compute post-cap weighted positive/negative advantage totals at both group and task granularity."""
    by_task = collections.defaultdict(lambda: {"pos_wA": 0.0, "neg_wA": 0.0, "pos_turns": 0, "neg_turns": 0})
    by_group = collections.defaultdict(lambda: {"pos_wA": 0.0, "neg_wA": 0.0, "pos_turns": 0, "neg_turns": 0})
    for samp in samples:
        if samp.get("is_sft_anchor"):
            continue
        tname = str(samp["group"][0])
        gname = f"{samp['group'][0]}/{samp['group'][1]}" if len(samp["group"]) >= 2 else tname
        wa = float(samp["weight"]) * float(samp["advantage"])
        for bucket in (by_task[tname], by_group[gname]):
            if samp["advantage"] > 0:
                bucket["pos_wA"] += wa
                bucket["pos_turns"] += 1
            elif samp["advantage"] < 0:
                bucket["neg_wA"] += wa
                bucket["neg_turns"] += 1
    return {k: dict(v) for k, v in sorted(by_task.items())}, {k: dict(v) for k, v in sorted(by_group.items())}


def build_round(a):
    global AD
    AD = _ResultJsonAdapter
    a.out.mkdir(parents=True, exist_ok=True)

    by_attempt = collections.defaultdict(list)
    for r in episode_rows(a.root, a.policy_version):
        by_attempt[(*AD.group_key(r), r["attempt"])].append(r)
    rows, duplicates = [], 0
    for key in sorted(by_attempt):
        cand = sorted(by_attempt[key], key=lambda r: r["episode_dir"])
        valid = [r for r in cand if r["status"] == "valid"]
        duplicates += len(cand) - 1
        if len(valid) > 1:
            print("WARNING two valid transcripts for %s: keeping %s" % (key, valid[0]["episode_dir"]), file=sys.stderr)
        rows.append(valid[0] if valid else cand[0])

    groups = collections.defaultdict(list)
    for r in rows:
        groups[AD.group_key(r)].append(r)

    samples, gstats = [], []
    long_turns = {}
    post_success = {"by_episode": {}, "unaligned": []}
    by_task = collections.defaultdict(lambda: {
        "total_groups": 0, "mix_groups": 0, "zero_groups": 0, "dropped_invalid": 0,
        "pos_eps": 0, "neg_eps": 0, "pos_turns": 0, "neg_turns": 0,
        "pos_tokens": 0, "neg_tokens": 0, "pos_wA_pre_cap": 0.0, "neg_wA_pre_cap": 0.0,
        "pos_wA": 0.0, "neg_wA": 0.0,
    })

    for gk in sorted(groups):
        eps = sorted(groups[gk], key=lambda r: r["attempt"])
        task_name = str(gk[0]) if isinstance(gk, (list, tuple)) and gk else str(gk)
        tstat = by_task[task_name]
        tstat["total_groups"] += 1

        valid = [r for r in eps if r["status"] == "valid"]
        n_launched = max(a.group_size, len(eps))
        g = {"group": list(gk), "n": n_launched, "found": len(eps), "valid": len(valid),
             "solved": sum(int(r["reward_terminal"]) for r in valid)}
        if len(valid) * 2 < n_launched or len(valid) < 2:
            g["used"] = "dropped_invalid"
            tstat["dropped_invalid"] += 1
            gstats.append(g)
            continue

        rs = [r["reward"] for r in valid]
        mean_r = sum(rs) / len(rs)
        var_r = sum((x - mean_r) ** 2 for x in rs) / len(rs)
        std_r = var_r ** 0.5
        for i, r in enumerate(valid):
            if a.mode == "drgrpo":
                r["advantage"] = rs[i] - mean_r
            elif a.mode == "grpo":
                r["advantage"] = 0.0 if std_r == 0.0 else (rs[i] - mean_r) / (std_r + 1e-6)
            elif a.mode == "rloo":
                others = rs[:i] + rs[i + 1:]
                r["advantage"] = rs[i] - sum(others) / len(others)
            else:
                r["advantage"] = r["reward"]
            r["raw_advantage"] = float(r["advantage"])

        is_zero = all(r["advantage"] == 0 for r in valid)
        if is_zero and a.all1_pos_adv > 0 and all(r["reward"] >= 1.0 for r in valid):
            for r in valid:
                if r["n_records"] <= 8:
                    r["advantage"] = float(a.all1_pos_adv)
            is_zero = all(r["advantage"] == 0 for r in valid)
        g["used"] = "zero_advantage" if is_zero else "trained"
        g["raw_advantages"] = [round(float(r["raw_advantage"]), 6) for r in valid]
        if is_zero:
            tstat["zero_groups"] += 1
        else:
            tstat["mix_groups"] += 1
        gstats.append(g)

        for r in valid:
            key = _episode_key(AD, gk, r["attempt"])
            raw_adv = float(r["raw_advantage"])
            adv = float(r["advantage"])
            if adv == 0.0:
                continue
            if adv < 0.0 and a.max_abs_neg > 0:
                adv = max(adv, -float(a.max_abs_neg))
            ep = Path(r["episode_dir"])
            turns = sorted((ep / "rl_turns").glob("turn_*.json.gz"))
            rng = random.Random(int(hashlib.sha256(f"{a.round_seed}|{key}".encode()).hexdigest()[:16], 16))
            cap = min(a.turns_per_episode, a.max_neg_turns) if (adv < 0 and a.max_neg_turns > 0) else a.turns_per_episode
            k = min(cap, len(turns))
            chosen = sorted(rng.sample(range(len(turns)), k))

            tok_cache = {}
            def get_tok(ti):
                if ti not in tok_cache:
                    tok_cache[ti] = _turn_tokens(turns[ti])
                return tok_cache[ti]

            excl = set()
            if a.max_output_tokens or a.max_total_tokens:
                long_ = []
                for t in range(len(turns)):
                    p_t, o_t = get_tok(t)
                    if _too_long(p_t, o_t, a.max_output_tokens, a.max_total_tokens):
                        long_.append(t)
                if long_:
                    long_turns[key] = long_
                    excl |= set(long_)
            if a.drop_post_success and r["reward_terminal"] == 1:
                ps = AD.post_success_turns(ep, len(turns))
                if ps is None:
                    post_success["unaligned"].append(key)
                elif ps["excluded"] or ps["finish_kept"]:
                    post_success["by_episode"][key] = ps
                    excl |= set(ps["excluded"])
            # Early-turn negative exemption applies unconditionally (even when len(turns) <= min_neg_turn)
            if adv < 0.0 and a.min_neg_turn > 0:
                excl |= set(range(min(a.min_neg_turn, len(turns))))
            if excl:
                keep = [t for t in chosen if t not in excl]
                spare = [t for t in range(len(turns)) if t not in excl and t not in chosen]
                k = min(k, len(turns) - len(excl))
                chosen = sorted(keep + rng.sample(spare, max(0, k - len(keep))))
            if not chosen:
                continue

            o_toks = {ti: max(1, get_tok(ti)[1]) for ti in chosen}
            ep_o_sum = float(sum(o_toks.values()))
            scale_sub = float(len(turns) - len(excl)) / float(len(chosen)) if len(turns) - len(excl) > len(chosen) else 1.0

            if a.weight_mode == "token-mean":
                wts = {ti: float(o_toks[ti]) * scale_sub for ti in chosen}
            elif a.weight_mode == "episode-token-mean":
                wts = {ti: float(o_toks[ti]) / ep_o_sum for ti in chosen}
            else:
                wts = {ti: 1.0 / float(len(chosen)) for ti in chosen}

            if adv > 0:
                tstat["pos_eps"] += 1
            else:
                tstat["neg_eps"] += 1

            for ti in chosen:
                w = wts[ti]
                ot = o_toks[ti]
                if adv > 0:
                    tstat["pos_turns"] += 1
                    tstat["pos_tokens"] += ot
                    tstat["pos_wA_pre_cap"] += w * adv
                else:
                    tstat["neg_turns"] += 1
                    tstat["neg_tokens"] += ot
                    tstat["neg_wA_pre_cap"] += w * adv
                samples.append({
                    "episode": key, "episode_dir": str(ep), "turn_file": turns[ti].name,
                    "turn": ti, "n_turns": len(turns), "k": len(chosen),
                    "o_tokens": ot, "group": list(gk), "reward": r["reward"],
                    "raw_advantage": raw_adv, "clipped_advantage": adv,
                    "advantage": adv, "weight": w, "policy_version": a.policy_version,
                    "is_sft_anchor": False,
                })

    # Apply Zero-Unlearning negative-to-positive advantage mass cap (per-task or per-group)
    cap_scales = _apply_neg_cap(samples, a.neg_to_pos_cap, a.neg_cap_scope)

    # Audit post-cap balance at BOTH task and group granularity
    post_by_task, post_by_group = _summarize_wa_balance(samples)
    for tname, agg in post_by_task.items():
        by_task[tname]["pos_wA"] = agg["pos_wA"]
        by_task[tname]["neg_wA"] = agg["neg_wA"]

    # Optional synchronous SFT anchor mixing (rows tagged is_sft_anchor=True for train_rl.py)
    n_sft_anchors = 0
    if a.sft_anchor_jsonl is not None:
        with open(a.sft_anchor_jsonl) as af:
            for line in af:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rec["is_sft_anchor"] = True
                rec.setdefault("advantage", 0.0)
                rec.setdefault("weight", 1.0)
                samples.append(rec)
                n_sft_anchors += 1

    order = random.Random(a.round_seed).sample(range(len(samples)), len(samples))
    with open(a.out / "samples.jsonl", "w") as f:
        for i in order:
            f.write(json.dumps(samples[i]) + "\n")

    status = collections.Counter(r["status"] for r in rows)
    kinds = collections.Counter(AD.outcome_kind(r) for r in rows if r["status"] == "valid")
    stats = {
        "policy_version": a.policy_version, "mode": a.mode, "weight_mode": a.weight_mode,
        "neg_cap_scope": a.neg_cap_scope, "neg_to_pos_cap": a.neg_to_pos_cap,
        "max_abs_neg": a.max_abs_neg, "min_neg_turn": a.min_neg_turn, "all1_pos_adv": a.all1_pos_adv,
        "turns_per_episode": a.turns_per_episode, "round_seed": a.round_seed,
        "episodes": len(rows), "duplicate_transcripts_dropped": duplicates,
        "status": dict(status), "valid_outcomes": dict(kinds),
        "success_rate_valid": (sum(r["reward_terminal"] for r in rows if r["status"] == "valid") /
                               max(1, sum(1 for r in rows if r["status"] == "valid"))),
        "groups": len(gstats), "groups_used": dict(collections.Counter(g["used"] for g in gstats)),
        "trained_episodes": len({s["episode"] for s in samples if not s.get("is_sft_anchor")}),
        "samples": len(samples), "rl_samples": len(samples) - n_sft_anchors, "sft_anchor_samples": n_sft_anchors,
        "cap_scales_applied": {str(k): round(float(v), 6) for k, v in cap_scales.items()},
        "by_task": {k: dict(v) for k, v in sorted(by_task.items())},
        "by_group_balance": post_by_group,
        "episode_elapsed_s": sorted(r.get("elapsed_s") or 0 for r in rows),
        "max_output_tokens": a.max_output_tokens, "max_total_tokens": a.max_total_tokens,
        "drop_post_success": a.drop_post_success,
        "long_turns_excluded": {"episodes": len(long_turns), "turns": sum(len(v) for v in long_turns.values())},
        "group_table": gstats,
    }
    with open(a.out / "round_stats.json", "w") as sf:
        json.dump(stats, sf, indent=1)

    tot_pos_wA = sum(v["pos_wA"] for v in by_task.values())
    tot_neg_wA = sum(v["neg_wA"] for v in by_task.values())
    zero_mix_tasks = [t for t, v in sorted(by_task.items()) if v["mix_groups"] == 0]
    print("Built %s/samples.jsonl: mode=%s weight_mode=%s neg_cap_scope=%s samples=%d (rl=%d sft_anchor=%d) trained_eps=%d groups_used=%s" % (
        a.out, a.mode, a.weight_mode, a.neg_cap_scope, len(samples), stats["rl_samples"], n_sft_anchors,
        stats["trained_episodes"], stats["groups_used"]))
    print("%-28s %4s %4s %4s %6s %6s %10s %10s" % ("Task", "MIX", "+Ep", "-Ep", "+Trn", "-Trn", "+sum(wA)", "-sum(wA)"))
    for t, v in sorted(by_task.items(), key=lambda kv: (-kv[1]["mix_groups"], kv[0])):
        print("%-28s %4d %4d %4d %6d %6d %+10.1f %+10.1f" % (
            t, v["mix_groups"], v["pos_eps"], v["neg_eps"], v["pos_turns"], v["neg_turns"], v["pos_wA"], v["neg_wA"]))
    ratio = abs(tot_neg_wA) / max(abs(tot_pos_wA), 1e-9)
    print("TOTAL weighted adv balance: +%.1f vs %.1f (|neg/pos|=%.2fx)" % (tot_pos_wA, tot_neg_wA, ratio))
    if zero_mix_tasks:
        print("WARNING: 0-MIX tasks (completely absent from training!): %s" % zero_mix_tasks, file=sys.stderr)
    return stats


def make_arg_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--policy-version", required=True)
    ap.add_argument("--round-seed", required=True, type=int)
    ap.add_argument("--mode", choices=("drgrpo", "grpo", "rloo", "success"), default="drgrpo",
                    help="Group advantage estimator (default: drgrpo, mean-centered per Appendix F.1)")
    ap.add_argument("--weight-mode", choices=("token-mean", "episode-token-mean", "episode-mean"), default="episode-token-mean",
                    help="Loss aggregation weighting (episode-token-mean = token-mean inside episode + 1/L_i normalization)")
    ap.add_argument("--turns-per-episode", type=int, default=64)
    ap.add_argument("--max-neg-turns", type=int, default=12, help="cap sampled turns on negative episodes (0=no cap) to prevent long looping bloat")
    ap.add_argument("--group-size", type=int, required=True, help="episodes launched per group; missing ones count as invalid")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--adapter", default="result_json", help="harness adapter (default: result_json)")
    ap.add_argument("--max-output-tokens", type=int, default=0)
    ap.add_argument("--drop-post-success", action="store_true")
    ap.add_argument("--max-total-tokens", type=int, default=48000)
    ap.add_argument("--min-neg-turn", type=int, default=1, help="0-indexed turn floor for negative gradients (1 = exempt Turn 0, incl. 1-turn failures)")
    ap.add_argument("--neg-to-pos-cap", type=float, default=0.18, help="max |neg_wA| / pos_wA cap (Zero-Unlearning guardrail; <0 disables)")
    ap.add_argument("--neg-cap-scope", choices=("task", "group"), default="task",
                    help="Granularity for negative-to-positive advantage mass cap (task = per-task as used in training; group = per-group)")
    ap.add_argument("--max-abs-neg", type=float, default=0.25, help="clip negative episode advantage to >= -max_abs_neg (0=disable)")
    ap.add_argument("--all1-pos-adv", type=float, default=0.0,
                    help="optional gentle positive adv for ALL1 <=8-turn wins (default: 0.0 = strict zero-variance filtering per Appendix F.1)")
    ap.add_argument("--sft-anchor-jsonl", type=Path, default=None,
                    help="optional JSONL of SFT anchor turns to mix into samples.jsonl with is_sft_anchor=True")
    return ap


def main():
    a = make_arg_parser().parse_args()
    build_round(a)


if __name__ == "__main__":
    main()
