#!/usr/bin/env python3
"""Turn one round of RoboDojo RL rollouts into Standard GRPO / Dr.GRPO / RLOO / Success samples.

Upgraded after Round 1 (v001) post-mortem to align with MIT Han Lab PEAR (arXiv:2611.18562):
  - Default --mode grpo: Standard GRPO A_i = (r_i - mean) / (std + 1e-6), zero-variance groups dropped.
  - Default --weight-mode token-mean: sets per-turn sample weight = output_token_count (T_s) so
    train_rl.py computes exact PEAR token-mean loss:
        sum_s (lt_s.mean() * T_s) / sum_s T_s == (sum_s sum_t w_t l_t) / (sum_s T_s)
    Also supports:
      * episode-token-mean: weight = T_s / sum_{s' in ep} T_{s'} (exact token-mean inside episode + exact +/- zero-sum across episodes)
      * episode-mean: original 1 / k_e weighting
  - Default --turns-per-episode 64: keeps full trajectories (up to 64 turns) without aggressive turn subsampling.
  - Prints & logs full per-task MIX group coverage and +/- weighted advantage balance audit.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--policy-version", required=True)
    ap.add_argument("--round-seed", required=True, type=int)
    ap.add_argument("--mode", choices=("grpo", "drgrpo", "rloo", "success"), default="grpo")
    ap.add_argument("--weight-mode", choices=("token-mean", "episode-token-mean", "episode-mean"), default="episode-token-mean",
                    help="Loss aggregation weighting (token-mean = exact PEAR loss_agg_mode: token-mean)")
    ap.add_argument("--turns-per-episode", type=int, default=64)
    ap.add_argument("--max-neg-turns", type=int, default=12, help="cap sampled turns on negative episodes (0=no cap) to prevent long looping bloat")
    ap.add_argument("--group-size", type=int, required=True, help="episodes launched per group; missing ones count as invalid")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--adapter", default="result_json",
                    help="harness adapter (rl/adapters/<name>.py)")
    ap.add_argument("--max-output-tokens", type=int, default=0)
    ap.add_argument("--drop-post-success", action="store_true")
    ap.add_argument("--max-total-tokens", type=int, default=48000)
    ap.add_argument("--min-neg-turn", type=int, default=1, help="0-indexed turn floor for negative gradients (1 = exempt Turn 1)")
    ap.add_argument("--neg-to-pos-cap", type=float, default=0.18, help="per-task max |neg_wA| / pos_wA cap (Zero-Unlearning guardrail)")
    ap.add_argument("--max-abs-neg", type=float, default=0.25, help="clip negative episode advantage to >= -max_abs_neg")
    ap.add_argument("--all1-pos-adv", type=float, default=0.30, help="gentle positive adv for ALL1 clean <=8-turn wins (0=disable)")
    a = ap.parse_args()

    global AD
    try:
        AD = _ResultJsonAdapter
    except (ImportError, ValueError) as e:
        ap.error(f"--adapter {a.adapter}: {e}")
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
        "pos_tokens": 0, "neg_tokens": 0, "pos_wA": 0.0, "neg_wA": 0.0,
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
            if a.mode == "grpo":
                r["advantage"] = 0.0 if std_r == 0.0 else (rs[i] - mean_r) / (std_r + 1e-6)
            elif a.mode == "drgrpo":
                r["advantage"] = rs[i] - mean_r
            elif a.mode == "rloo":
                others = rs[:i] + rs[i + 1:]
                r["advantage"] = rs[i] - sum(others) / len(others)
            else:
                r["advantage"] = r["reward"]

        is_zero = all(r["advantage"] == 0 for r in valid)
        if is_zero and a.all1_pos_adv > 0 and all(r["reward"] >= 1.0 for r in valid):
            for r in valid:
                if r["n_records"] <= 8:
                    r["advantage"] = float(a.all1_pos_adv)
            is_zero = all(r["advantage"] == 0 for r in valid)
        g["used"] = "zero_advantage" if is_zero else "trained" 
        if is_zero:
            tstat["zero_groups"] += 1
        else:
            tstat["mix_groups"] += 1
        gstats.append(g)

        for r in valid:
            key = _episode_key(AD, gk, r["attempt"])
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

            # Cache token counts once per turn (used for both length filter & token-mean weight)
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
            if adv < 0.0 and a.min_neg_turn > 0 and len(turns) > a.min_neg_turn:
                excl |= set(range(a.min_neg_turn))
            if excl:
                keep = [t for t in chosen if t not in excl]
                spare = [t for t in range(len(turns)) if t not in excl and t not in chosen]
                k = min(k, len(turns) - len(excl))
                chosen = sorted(keep + rng.sample(spare, k - len(keep)))
            if not chosen:
                continue

            # Compute output tokens for chosen turns
            o_toks = {ti: max(1, get_tok(ti)[1]) for ti in chosen}
            ep_o_sum = float(sum(o_toks.values()))
            scale_sub = float(len(turns) - len(excl)) / float(len(chosen)) if len(turns) - len(excl) > len(chosen) else 1.0

            if a.weight_mode == "token-mean":
                # Exact PEAR token-mean (with unbiased Horvitz-Thompson scaling if turns were subsampled)
                wts = {ti: float(o_toks[ti]) * scale_sub for ti in chosen}
            elif a.weight_mode == "episode-token-mean":
                # Exact token-mean within episode + exact episode-level +/- zero-sum balance
                wts = {ti: float(o_toks[ti]) / ep_o_sum for ti in chosen}
            else:
                # Original episode-mean (1 / k_e)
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
                    tstat["pos_wA"] += w * adv
                else:
                    tstat["neg_turns"] += 1
                    tstat["neg_tokens"] += ot
                    tstat["neg_wA"] += w * adv
                samples.append({
                    "episode": key, "episode_dir": str(ep), "turn_file": turns[ti].name,
                    "turn": ti, "n_turns": len(turns), "k": len(chosen),
                    "o_tokens": ot, "group": list(gk), "reward": r["reward"],
                    "advantage": adv, "weight": w, "policy_version": a.policy_version,
                })

    # Zero-Unlearning per-task neg_to_pos_cap enforcement
    if a.neg_to_pos_cap >= 0:
        for tname, v in by_task.items():
            pos_wa = float(v["pos_wA"])
            neg_wa = float(v["neg_wA"])
            if neg_wa < 0.0:
                max_neg = a.neg_to_pos_cap * max(pos_wa, 0.0)
                if abs(neg_wa) > max_neg:
                    scale = max_neg / max(abs(neg_wa), 1e-12)
                    for samp in samples:
                        if samp["group"][0] == tname and samp["advantage"] < 0:
                            samp["advantage"] = float(samp["advantage"]) * scale
                    v["neg_wA"] = neg_wa * scale
    order = random.Random(a.round_seed).sample(range(len(samples)), len(samples))
    with open(a.out / "samples.jsonl", "w") as f:
        for i in order:
            f.write(json.dumps(samples[i]) + "\n")

    status = collections.Counter(r["status"] for r in rows)
    kinds = collections.Counter(AD.outcome_kind(r) for r in rows if r["status"] == "valid")
    stats = {
        "policy_version": a.policy_version, "mode": a.mode, "weight_mode": a.weight_mode,
        "turns_per_episode": a.turns_per_episode, "round_seed": a.round_seed,
        "episodes": len(rows), "duplicate_transcripts_dropped": duplicates,
        "status": dict(status), "valid_outcomes": dict(kinds),
        "success_rate_valid": (sum(r["reward_terminal"] for r in rows if r["status"] == "valid") /
                               max(1, sum(1 for r in rows if r["status"] == "valid"))),
        "groups": len(gstats), "groups_used": dict(collections.Counter(g["used"] for g in gstats)),
        "trained_episodes": len({s["episode"] for s in samples}), "samples": len(samples),
        "by_task": {k: dict(v) for k, v in sorted(by_task.items())},
        "episode_elapsed_s": sorted(r.get("elapsed_s") or 0 for r in rows),
        "max_output_tokens": a.max_output_tokens, "max_total_tokens": a.max_total_tokens,
        "drop_post_success": a.drop_post_success,
        "long_turns_excluded": {"episodes": len(long_turns), "turns": sum(len(v) for v in long_turns.values())},
        "group_table": gstats,
    }
    json.dump(stats, open(a.out / "round_stats.json", "w"), indent=1)

    # Audit printout
    tot_pos_wA = sum(v["pos_wA"] for v in by_task.values())
    tot_neg_wA = sum(v["neg_wA"] for v in by_task.values())
    zero_mix_tasks = [t for t, v in sorted(by_task.items()) if v["mix_groups"] == 0]
    print("Built %s/samples.jsonl: mode=%s weight_mode=%s samples=%d trained_eps=%d groups_used=%s" % (
        a.out, a.mode, a.weight_mode, len(samples), stats["trained_episodes"], stats["groups_used"]))
    print("%-28s %4s %4s %4s %6s %6s %10s %10s" % ("Task", "MIX", "+Ep", "-Ep", "+Trn", "-Trn", "+sum(wA)", "-sum(wA)"))
    for t, v in sorted(by_task.items(), key=lambda kv: (-kv[1]["mix_groups"], kv[0])):
        print("%-28s %4d %4d %4d %6d %6d %+10.1f %+10.1f" % (
            t, v["mix_groups"], v["pos_eps"], v["neg_eps"], v["pos_turns"], v["neg_turns"], v["pos_wA"], v["neg_wA"]))
    ratio = abs(tot_neg_wA) / max(abs(tot_pos_wA), 1e-9)
    print("TOTAL weighted adv balance: +%.1f vs %.1f (|neg/pos|=%.2fx)" % (tot_pos_wA, tot_neg_wA, ratio))
    if zero_mix_tasks:
        print("WARNING: 0-MIX tasks (completely absent from training!): %s" % zero_mix_tasks, file=sys.stderr)


if __name__ == "__main__":
    main()
