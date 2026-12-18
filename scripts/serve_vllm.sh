#!/usr/bin/env bash
set -euo pipefail

# Generic lossless BF16 vLLM server launcher for NativeRUA checkpoints.
# Supports Qwen3.5-9B / Qwen3.8-27B (MODEL_FAMILY=qwen3) and Qwen4-35B-A3B (MODEL_FAMILY=qwen4).

MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH=/path/to/checkpoint}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3.5-9B}"
MODEL_FAMILY="${MODEL_FAMILY:-qwen3}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-18080}"
TP_SIZE="${TP_SIZE:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
MIN_PIXELS="${MIN_PIXELS:-65536}"
MAX_PIXELS="${MAX_PIXELS:-327680}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.88}"
SEED="${SEED:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

export TOKENIZERS_PARALLELISM=false
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

EXTRA_ARGS=()
if [ "$MODEL_FAMILY" = "qwen4" ]; then
  EXTRA_ARGS+=(
    --engram-config '{"cpu_offload":true}'
    --reasoning-parser qwen4
    --tool-call-parser qwen4
    --default-chat-template-kwargs '{"reasoning_effort":"high","preserve_thinking":true}'
  )
else
  EXTRA_ARGS+=(
    --reasoning-parser qwen3
    --tool-call-parser qwen3_coder
    --default-chat-template-kwargs '{"enable_thinking":true}'
  )
fi

exec "$PYTHON_BIN" -u -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  --host "$HOST" --port "$PORT" \
  --served-model-name "$MODEL_NAME" \
  --tensor-parallel-size "$TP_SIZE" \
  --dtype bfloat16 --kv-cache-dtype auto \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --seed "$SEED" \
  --limit-mm-per-prompt '{"image":16,"video":0}' \
  --mm-processor-kwargs "{\"min_pixels\":${MIN_PIXELS},\"max_pixels\":${MAX_PIXELS}}" \
  --chat-template-content-format openai \
  --no-enable-prefix-caching \
  --enable-auto-tool-choice \
  "${EXTRA_ARGS[@]}"
