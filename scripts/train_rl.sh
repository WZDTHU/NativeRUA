#!/usr/bin/env bash
set -euo pipefail

# Generic multi-GPU Guarded On-Policy RL launcher (Dr.GRPO / Step-GRPO / RLOO).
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

export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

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
  "$@"
