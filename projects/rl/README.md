# Guarded On-Policy RL (`projects/rl`)

End-to-end online RL post-training pipeline (GRPO / Dr.GRPO / RLOO / Step-GRPO) with strict token-level Train/Serve alignment.

## Files
- `proxy.py` — Lightweight FastAPI proxy sitting between the Harness and vLLM to record exact per-turn `prompt_token_ids`, `output_token_ids`, and `logprobs` (`rl_turns/turn_NNN.json.gz`).
- `check_gate_a.py` — Pre-flight Gate-A verifier checking byte-level prompt/token alignment between serving and training.
- `build_round.py` — Converts rollout directories (`result.json` + `rl_turns/`) into advantage-weighted `samples.jsonl` with Zero-Unlearning guardrails (`min_neg_turn`, negative-to-positive advantage cap, `episode-token-mean`).
- `plan.py` — Distributed rank batching and token-balanced step scheduling (`stride` / `balanced`).
- `rl_loss.py` — Clipped policy-gradient loss with dual-clip and truncated importance sampling (TIS).
- `rl_sampling.py` — Token-ID and logprob alignment helpers.
- `train_rl.py` — Multi-node FSDP2/HSDP RL trainer (`torchrun`).

## Quickstart
See [`scripts/train_rl.sh`](../../scripts/train_rl.sh).
