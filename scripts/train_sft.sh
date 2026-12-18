#!/usr/bin/env bash
set -euo pipefail

# Generic multi-GPU FSDP2/HSDP Stage-2 SFT launcher (frozen ViT + 1D Wasserstein-1 numeric loss).
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TORCHRUN_BIN="${TORCHRUN_BIN:-torchrun}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"

BASE_MODEL="${BASE_MODEL:?Set BASE_MODEL=/path/to/base_or_cpt_checkpoint}"
DATA_INDEX="${DATA_INDEX:?Set DATA_INDEX=/path/to/sft_index.json}"
OUTPUT_DIR="${OUTPUT_DIR:?Set OUTPUT_DIR=/path/to/output_dir}"
EPOCHS="${EPOCHS:-5}"
LR="${LR:-8e-6}"
GLOBAL_BATCH="${GLOBAL_BATCH:-64}"
HSDP_SHARD="${HSDP_SHARD:-8}"
THINK_WEIGHT="${THINK_WEIGHT:-0.6}"
NUM_WEIGHT="${NUM_WEIGHT:-0.25}"

export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

exec "$TORCHRUN_BIN" \
  --nnodes="$NNODES" --nproc_per_node="$NPROC_PER_NODE" --node_rank="$NODE_RANK" \
  --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
  "$REPO_ROOT/projects/sft/train_sft.py" \
  --model "$BASE_MODEL" \
  --index "$DATA_INDEX" \
  --output "$OUTPUT_DIR" \
  --epochs "$EPOCHS" \
  --lr "$LR" \
  --global-batch "$GLOBAL_BATCH" \
  --hsdp-shard "$HSDP_SHARD" \
  --think-loss-weight "$THINK_WEIGHT" \
  --num-loss-weight "$NUM_WEIGHT" \
  "$@"
