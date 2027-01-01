#!/usr/bin/env python3
"""Unit tests verifying RL advantage construction, PPO + Schulman KL + SFT anchor losses,
and place-weighted Wasserstein-1 number token loss against the paper specification.

Covers:
  1. Mixed group advantage: default `drgrpo` (mean-centered, no std division) vs `grpo` (std-normalized),
     with both `raw_advantage` and post-guardrail `advantage` recorded.
  2. All-success zero-variance group dropped by default (`--all1-pos-adv 0.0`) and Turn-0 exemption
     enforced even on 1-turn failed episodes (`len(turns) == 1`).
  3. Two groups within the same task: verifies both `--neg-cap-scope task` and `--neg-cap-scope group`
     and confirms both per-task and per-group positive/negative weighted advantage totals are audited.
  4. `rl_loss.py`: verifies differentiated Schulman k3 KL penalty, optional TIS (`use_tis=False`),
     optional dual-clip (`dual_clip=0`), reasoning token weighting, and synchronous `sft_anchor_token_loss`.
  5. `wasserstein_number_loss.py`: verifies decimal-place weighting, literal-level averaging, and sign-flip term.
"""
import gzip
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "projects" / "rl"))
sys.path.insert(0, str(ROOT / "projects" / "sft"))

import build_round  # noqa: E402


def _make_episode(ep_dir: Path, task: str, init: int, attempt: int, reward: float, n_turns: int, policy_version: str = "v1"):
    ep_dir.mkdir(parents=True, exist_ok=True)
    turns_dir = ep_dir / "rl_turns"
    turns_dir.mkdir(exist_ok=True)
    (ep_dir / "result.json").write_text(json.dumps({
        "task": task, "init": init, "attempt": attempt, "valid": True,
        "reward": reward, "requests": n_turns, "end_turn": n_turns - 1,
    }))
    for t in range(n_turns):
        rec = {
            "policy_version": policy_version,
            "prompt_token_ids": [1, 2, 3, 4],
            "output_token_ids": [10, 11, 12, 13],
            "output_logprobs": [-0.5, -0.5, -0.5, -0.5],
            "messages": [],
            "request": {},
        }
        (turns_dir / f"turn_{t:03d}.json.gz").write_bytes(gzip.compress(json.dumps(rec).encode()))


class BuildRoundAuditTests(unittest.TestCase):
    def test_1_mixed_group_default_drgrpo_vs_grpo(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "rollouts"
            _make_episode(root / "ep0", "task_a", 0, 0, reward=1.0, n_turns=3)
            _make_episode(root / "ep1", "task_a", 0, 1, reward=0.0, n_turns=3)
            _make_episode(root / "ep2", "task_a", 0, 2, reward=0.0, n_turns=3)
            _make_episode(root / "ep3", "task_a", 0, 3, reward=0.0, n_turns=3)

            # Default mode must be drgrpo (mean-centered: +0.75, -0.25 without std division)
            out_dr = Path(td) / "out_dr"
            args = build_round.make_arg_parser().parse_args([
                "--root", str(root), "--policy-version", "v1", "--round-seed", "42",
                "--group-size", "4", "--out", str(out_dr), "--max-abs-neg", "0", "--neg-to-pos-cap", "-1",
            ])
            self.assertEqual(args.mode, "drgrpo")
            self.assertEqual(args.all1_pos_adv, 0.0)
            build_round.build_round(args)
            rows = [json.loads(l) for l in (out_dr / "samples.jsonl").read_text().splitlines()]
            pos_raw = {round(r["raw_advantage"], 6) for r in rows if r["reward"] == 1.0}
            neg_raw = {round(r["raw_advantage"], 6) for r in rows if r["reward"] == 0.0}
            self.assertEqual(pos_raw, {0.75})
            self.assertEqual(neg_raw, {-0.25})

            # Explicit grpo divides by std = sqrt(3)/4 ~= 0.433013
            out_gr = Path(td) / "out_gr"
            args_gr = build_round.make_arg_parser().parse_args([
                "--root", str(root), "--policy-version", "v1", "--round-seed", "42",
                "--mode", "grpo", "--group-size", "4", "--out", str(out_gr),
                "--max-abs-neg", "0", "--neg-to-pos-cap", "-1",
            ])
            build_round.build_round(args_gr)
            rows_gr = [json.loads(l) for l in (out_gr / "samples.jsonl").read_text().splitlines()]
            pos_gr = next(r["raw_advantage"] for r in rows_gr if r["reward"] == 1.0)
            self.assertAlmostEqual(pos_gr, 0.75 / ((3.0 / 16.0) ** 0.5 + 1e-6), places=4)

    def test_2_all1_dropped_and_single_turn_failure_exempted(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "rollouts"
            # Group 0: all success (zero variance) -> must be dropped by default
            _make_episode(root / "g0_a0", "task_b", 0, 0, reward=1.0, n_turns=3)
            _make_episode(root / "g0_a1", "task_b", 0, 1, reward=1.0, n_turns=4)
            # Group 1: mixed group where the failing episode has ONLY 1 turn -> Turn 0 must still be exempted
            _make_episode(root / "g1_a0", "task_b", 1, 0, reward=1.0, n_turns=3)
            _make_episode(root / "g1_a1", "task_b", 1, 1, reward=0.0, n_turns=1)

            out = Path(td) / "out"
            args = build_round.make_arg_parser().parse_args([
                "--root", str(root), "--policy-version", "v1", "--round-seed", "42",
                "--group-size", "2", "--out", str(out),
            ])
            stats = build_round.build_round(args)
            self.assertEqual(stats["groups_used"]["zero_advantage"], 1)
            self.assertEqual(stats["groups_used"]["trained"], 1)
            rows = [json.loads(l) for l in (out / "samples.jsonl").read_text().splitlines()]
            # Only positive episode turns from g1_a0 remain; 1-turn failure g1_a1 is exempted completely
            self.assertTrue(all(r["advantage"] > 0 for r in rows))
            self.assertEqual(len(rows), 3)

    def test_3_two_groups_same_task_per_task_vs_per_group_cap(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "rollouts"
            # Group 0: 3 wins, 1 fail (net positive heavy)
            for a, rew in [(0, 1.0), (1, 1.0), (2, 1.0), (3, 0.0)]:
                _make_episode(root / f"g0_a{a}", "task_c", 0, a, reward=rew, n_turns=3)
            # Group 1: 1 win, 3 fails (net negative heavy before capping)
            for a, rew in [(0, 1.0), (1, 0.0), (2, 0.0), (3, 0.0)]:
                _make_episode(root / f"g1_a{a}", "task_c", 1, a, reward=rew, n_turns=3)

            # Per-task cap (0.20): task total |neg_wA| <= 0.20 * task pos_wA, while g1 alone may exceed 0.20 * g1 pos_wA
            out_t = Path(td) / "out_task"
            args_t = build_round.make_arg_parser().parse_args([
                "--root", str(root), "--policy-version", "v1", "--round-seed", "42",
                "--group-size", "4", "--out", str(out_t),
                "--neg-to-pos-cap", "0.20", "--neg-cap-scope", "task", "--max-abs-neg", "0",
            ])
            st_t = build_round.build_round(args_t)
            bt = st_t["by_task"]["task_c"]
            self.assertLessEqual(abs(bt["neg_wA"]), 0.20 * bt["pos_wA"] + 1e-6)
            self.assertIn("task_c/0", st_t["by_group_balance"])
            self.assertIn("task_c/1", st_t["by_group_balance"])

            # Per-group cap (0.20): EVERY group individually satisfies |neg_wA| <= 0.20 * pos_wA
            out_g = Path(td) / "out_group"
            args_g = build_round.make_arg_parser().parse_args([
                "--root", str(root), "--policy-version", "v1", "--round-seed", "42",
                "--group-size", "4", "--out", str(out_g),
                "--neg-to-pos-cap", "0.20", "--neg-cap-scope", "group", "--max-abs-neg", "0",
            ])
            st_g = build_round.build_round(args_g)
            for gname, gb in st_g["by_group_balance"].items():
                self.assertLessEqual(abs(gb["neg_wA"]), 0.20 * gb["pos_wA"] + 1e-6, f"group {gname} exceeded cap")


try:
    import torch
    import rl_loss
    import wasserstein_number_loss as wnl
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
class LossAuditTests(unittest.TestCase):
    def test_4_ppo_kl_and_sft_anchor_backprop(self):
        lp = torch.tensor([-1.2, -0.8, -0.5, -0.9], requires_grad=True)
        lp_old = torch.tensor([-1.0, -0.8, -0.6, -0.9])
        lp_vllm = torch.tensor([-1.1, -0.8, -0.7, -0.9])
        lp_ref = torch.tensor([-0.9, -0.7, -0.5, -0.8])
        tmask = torch.tensor([True, True, False, False])

        # With KL beta > 0 and use_tis=False, dual_clip=0 (LIBERO / RoboTwin mode)
        lt, st = rl_loss.ppo_token_loss(
            lp, lp_old, lp_vllm, A=0.5,
            eps_low=0.20, eps_high=0.28, dual_clip=0.0, use_tis=False,
            lp_ref=lp_ref, kl_beta=0.055, think_mask=tmask, think_weight=0.60,
        )
        self.assertGreater(st["kl_ref"], 0.0)
        self.assertGreater(st["kl_loss"], 0.0)
        self.assertAlmostEqual(st["tis_mean"], 1.0, places=6)
        lt.mean().backward()
        self.assertIsNotNone(lp.grad)
        self.assertTrue(torch.isfinite(lp.grad).all())

        # KL must be strictly 0 when lp == lp_ref
        lp_eq = lp_ref.clone().detach().requires_grad_(True)
        _, st_eq = rl_loss.ppo_token_loss(lp_eq, lp_eq.detach(), lp_eq.detach(), A=0.0, lp_ref=lp_ref, kl_beta=0.06)
        self.assertAlmostEqual(st_eq["kl_ref"], 0.0, places=7)

        # Synchronous SFT anchor loss must backpropagate non-zero negative gradient
        lp_sft = torch.tensor([-2.0, -1.0, -0.5], requires_grad=True)
        sft_lt, sft_st = rl_loss.sft_anchor_token_loss(lp_sft, think_mask=torch.tensor([True, False, False]), think_weight=0.6)
        self.assertGreater(sft_st["sft_ce"], 0.0)
        sft_lt.mean().backward()
        self.assertTrue((lp_sft.grad < 0).all())

    def test_5_wasserstein_place_weights_and_carry_behavior(self):
        # Minimal mock tokenizer with single-digit tokens 0..9, '.', '+', '-'
        class _MockTok:
            def __init__(self):
                self._vocab = {str(d): d for d in range(10)}
                self._vocab.update({".": 10, "+": 11, "-": 12, " ": 13})
                self._inv = {v: k for k, v in self._vocab.items()}

            def get_vocab(self):
                return dict(self._vocab)

            def encode(self, s, add_special_tokens=False):
                return [self._vocab[ch] for ch in s]

            def convert_tokens_to_string(self, toks):
                return "".join(toks)

            def decode(self, ids, skip_special_tokens=False):
                return "".join(self._inv[i] for i in ids)

        spec = wnl.NumberTokenSpec(_MockTok())
        # Literal "-199": sign '-', digits 1, 9, 9 -> T_nu = 100 + 10 + 1 = 111
        y_ids = [12, 1, 9, 9]
        dw, dd, sw, sf, n_lit = spec.build_sample_tensors(y_ids)
        self.assertEqual(n_lit, 1)
        self.assertAlmostEqual(float(dw[1]), 100.0 / 111.0, places=5)
        self.assertAlmostEqual(float(dw[2]), 10.0 / 111.0, places=5)
        self.assertAlmostEqual(float(dw[3]), 1.0 / 111.0, places=5)
        self.assertAlmostEqual(float(sw[0]), 2.0 * 199.0 / 111.0, places=5)
        self.assertEqual(int(sf[0]), 11)  # opposite sign '+'

        # Verify place-weighted digit W1 for 199 -> 200 (199/111 ~= 1.7928) vs 199 -> 299 (100/111 ~= 0.9009)
        digit_ids_t = torch.tensor(spec.digit_ids, dtype=torch.long)
        digit_vals_t = torch.arange(10, dtype=torch.float32)
        dw_199, dd_199, sw_199, sf_199, _ = spec.build_sample_tensors([1, 9, 9])
        y_199 = torch.tensor([1, 9, 9], dtype=torch.long)

        def peaked_logits(pred_digits):
            lg = torch.full((3, 14), -50.0)
            for idx, d in enumerate(pred_digits):
                lg[idx, d] = 50.0
            return lg

        l_200 = float(wnl.compute_chunk_number_loss(peaked_logits([2, 0, 0]), y_199, dw_199, dd_199, sw_199, sf_199, digit_ids_t, digit_vals_t))
        l_299 = float(wnl.compute_chunk_number_loss(peaked_logits([2, 9, 9]), y_199, dw_199, dd_199, sw_199, sf_199, digit_ids_t, digit_vals_t))
        self.assertAlmostEqual(l_200, 199.0 / 111.0, places=4)
        self.assertAlmostEqual(l_299, 100.0 / 111.0, places=4)


if __name__ == "__main__":
    unittest.main()
