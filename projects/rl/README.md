# Guarded On-Policy RL (`projects/rl`)

End-to-end online RL post-training pipeline (Dr.GRPO / Step-GRPO / GRPO / RLOO) with strict token-level Train/Serve alignment (Gate-A / Gate-B), reference-policy Schulman KL regularization, and synchronous SFT anchor mixing.

## Files
- `proxy.py` — Lightweight FastAPI proxy sitting between the Harness and vLLM to record exact per-turn `prompt_token_ids`, `output_token_ids`, and `logprobs` (`rl_turns/turn_NNN.json.gz`).
- `check_gate_a.py` — Pre-flight Gate-A verifier checking byte-level prompt/token alignment between serving and training.
- `build_round.py` — Converts rollout directories (`result.json` + `rl_turns/`) into advantage-weighted `samples.jsonl` with Zero-Unlearning guardrails:
  - Default `--mode drgrpo` (mean-centered $\hat{A}_i = R_i - \bar{R}$, no std division; `--mode grpo/rloo/success` optional).
  - Default `--all1-pos-adv 0.0` (strict zero-variance group filtering).
  - Default `--min-neg-turn 1` (exempts Turn 0 from negative gradients, including 1-turn failed episodes).
  - Negative-to-positive advantage mass cap (`--neg-to-pos-cap`) with `--neg-cap-scope task` (default, per-task as used in training) or `--neg-cap-scope group` (per-group), auditing **both** per-task and per-group positive/negative totals in `round_stats.json` alongside raw and post-guardrail advantages.
  - Optional `--sft-anchor-jsonl` to mix clean SFT anchor turns (`is_sft_anchor=True`) for synchronous SFT anchoring.
- `plan.py` — Distributed rank batching and token-balanced step scheduling (`stride` / `balanced`).
- `rl_loss.py` — Unit-tested per-token loss primitives: asymmetric DAPO PPO clip, optional dual-clip, optional TIS, differentiated Schulman $k_3$ KL penalty (`kl_beta`, `lp_ref`), reasoning-token weighting (`think_weight`), and `sft_anchor_token_loss`.
- `rl_sampling.py` — Token-ID and logprob alignment helpers.
- `train_rl.py` — Multi-node FSDP2/HSDP RL trainer (`torchrun`) logging per-step `loss`, `rl_loss`, `pg_loss`, `kl_loss`, `sft_anchor_loss`, `kl_ref`, `approx_kl`, `clipfrac`, `ratio_mean`, `tis_mean`, and `grad_norm`.
- `test_rl_audit.py` — Unit tests covering `build_round.py`, `rl_loss.py`, and `projects/sft/wasserstein_number_loss.py`.

## Benchmark Stage-3 Recipes (Paper Table 9 Alignment)

| Benchmark | Mode & Rollout Config | KL (`KL_BETA`) | Sync SFT Anchor (`SFT_ANCHOR_WEIGHT`) | TIS / Dual-Clip | Think Weight | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **LIBERO** (`r1–r14`) | `drgrpo`, `G=8`, `BS=48`, `lr=1.2e-6` | `0.060 → 0.055` | `0.20 → 0.22` | `USE_TIS=0`, `DUAL_CLIP=0` | `0.60` | Clean-only negatives on perturbed rollouts |
| **RoboTwin 2.0** (`RL-C4`) | `drgrpo`, `G=6`, `BS=64`, `lr=1.2e-6` | `0.055` | `0.22` | `USE_TIS=0`, `DUAL_CLIP=0` | `0.60` | `--neg-to-pos-cap 0.45 --max-abs-neg 0.60` (per-task) |
| **RoboDojo** (9B) | Exploratory RL (`drgrpo`, `G=8`, `BS=128`, `lr=1.0e-6`) + Balanced RSFT & Soup | `0.0` | `0.0` in KL-free PPO steps (consolidation via SFT) | `USE_TIS=1 (2.0)`, `DUAL_CLIP=3.0` | `1.00` | Released `NativeRUA-9B-RoboDojo` is a balanced consolidation weight soup (`0.55 c2_bal + 0.25 c1_bal + 0.20 ep5`) |

## Example Launch Commands

```bash
# 1) Build guarded Dr.GRPO round with synchronous SFT anchor turns (e.g., RoboTwin / LIBERO)
python3 projects/rl/build_round.py \
  --root ./rollouts/round_01 \
  --policy-version r01 \
  --round-seed 42 \
  --mode drgrpo \
  --group-size 6 \
  --min-neg-turn 1 \
  --neg-to-pos-cap 0.45 \
  --neg-cap-scope task \
  --max-abs-neg 0.60 \
  --sft-anchor-jsonl ./anchors/clean_sft_anchors.jsonl \
  --out ./rounds/round_01

# 2) Train one round with Schulman KL + synchronous SFT anchor CE
INIT_CKPT=./runs/sft/epoch-2 \
REF_MODEL_PATH=./runs/sft/epoch-2 \
SAMPLES_JSONL=./rounds/round_01/samples.jsonl \
OUTPUT_DIR=./runs/rl_round_01 \
LR=1.2e-6 GLOBAL_BATCH=64 KL_BETA=0.055 SFT_ANCHOR_WEIGHT=0.22 \
THINK_LOSS_WEIGHT=0.60 USE_TIS=0 DUAL_CLIP=0 \
bash scripts/train_rl.sh

# 3) Run unit tests
python3 -m unittest projects/rl/test_rl_audit.py -v
```
