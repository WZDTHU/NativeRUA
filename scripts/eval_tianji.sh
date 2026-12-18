#!/usr/bin/env bash
set -euo pipefail

# Generic Tianji Pure-RGB bimanual inference runner (cpu-sim / snapshot / isaac-cat / isaac-ttt / live).
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
BACKEND="${BACKEND:-cpu-sim}"
VLLM_URL="${VLLM_URL:-http://127.0.0.1:18082/v1}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3.5-9B}"
THINKING_POLICY="${THINKING_POLICY:-fast_reflect}"
SNAPSHOT_DIR="${SNAPSHOT_DIR:-}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/runs/tianji_eval_$(date +%Y%m%d_%H%M%S)}"

if [ "$BACKEND" = "live" ]; then
  exec bash "$REPO_ROOT/src/nativerua/adapters/tianji_robot/scripts/launch_live_tianji.sh"
fi

export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
ARGS=(
  --backend "$BACKEND"
  --vllm-url "$VLLM_URL"
  --model "$MODEL_NAME"
  --thinking-policy "$THINKING_POLICY"
  --out-dir "$OUT_DIR"
)
if [ -n "$SNAPSHOT_DIR" ]; then
  ARGS+=(--snapshot-dir "$SNAPSHOT_DIR")
fi

exec "$PYTHON_BIN" -m nativerua.adapters.tianji_robot "${ARGS[@]}"
