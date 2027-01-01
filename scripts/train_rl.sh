#!/usr/bin/env bash
set -euo pipefail

# Generic multi-GPU Guarded On-Policy RL launcher (Dr.GRPO / Step-GRPO / GRPO / RLOO).
# Supports full Paper Eq. (19) & Table 9 constraints:
#   - Asymmetric DAPO clipping (EPS_LOW=0.20, EPS_HIGH=0.28)
#   - Differentiated Schulman k3 KL penalty (KL_BETA > 0, optional REF_MODEL_PATH)
#   - Synchronous SFT anchor CE mixing (SFT_ANCHOR_WEIGHT > 0 on is_sft_anchor=True rows)
#   - Optional rollout-correction TIS (USE_TIS=1/0) and dual-clip (DUAL_CLIP=3.0 or 0 to disable)
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TORCHRUN_BIN="${TORCHRUN_BIN:-torchrun}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29501}"

INIT_CKPT="${INIT_CKPT:?Set INIT_CKPT=/path/to/sft_checkpoint}"
SAMPLES_JSONL="${SAMPLES_JSONL:?Set SAMPLES_JSONL=/path/to/samples.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:?Set OUTPUT_DIR=/path/to/rl_output_dir}"
REF_FILES="${REF_FILES:-$INIT_CKPT}"
LR="${LR:-1.2e-6}"
GLOBAL_BATCH="${GLOBAL_BATCH:-64}"
GPUS_PER_NODE="${GPUS_PER_NODE:-$NPROC_PER_NODE}"
EPS_LOW="${EPS_LOW:-0.20}"
EPS_HIGH="${EPS_HIGH:-0.28}"
DUAL_CLIP="${DUAL_CLIP:-3.0}"
TIS_CAP="${TIS_CAP:-2.0}"
USE_TIS="${USE_TIS:-1}"
KL_BETA="${KL_BETA:-0.0}"
REF_MODEL_PATH="${REF_MODEL_PATH:-}"
SFT_ANCHOR_WEIGHT="${SFT_ANCHOR_WEIGHT:-0.0}"
THINK_LOSS_WEIGHT="${THINK_LOSS_WEIGHT:-1.0}"

export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

EXTRA_ARGS=()
if [[ "$USE_TIS" == "0" ]]; then
  EXTRA_ARGS+=(--no_tis)
fi
if [[ -n "$REF_MODEL_PATH" ]]; then
  EXTRA_ARGS+=(--ref_model_path "$REF_MODEL_PATH")
fi

exec "$TORCHRUN_BIN" \
  --nnodes="$NNODES" --nproc_per_node="$NPROC_PER_NODE" --node_rank="$NODE_RANK" \
  --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
  "$REPO_ROOT/projects/rl/train_rl.py" \
  --model_path "$INIT_CKPT" \
  --samples "$SAMPLES_JSONL" \
  --output_dir "$OUTPUT_DIR" \
  --ref_files "$REF_FILES" \
  --lr "$LR" \
  --global_batch "$GLOBAL_BATCH" \
  --gpus_per_node "$GPUS_PER_NODE" \
  --eps_low "$EPS_LOW" \
  --eps_high "$EPS_HIGH" \
  --dual_clip "$DUAL_CLIP" \
  --tis_cap "$TIS_CAP" \
  --kl_beta "$KL_BETA" \
  --sft_anchor_weight "$SFT_ANCHOR_WEIGHT" \
  --think_loss_weight "$THINK_LOSS_WEIGHT" \
  "${EXTRA_ARGS[@]}" \
  "$@"
