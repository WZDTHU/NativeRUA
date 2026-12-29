#!/usr/bin/env bash
set -euo pipefail

# Low-latency vLLM server for RoboDojo Real-time (frozen NativeRUA-9B-RoboDojo weights).
# Uses intra-NUMA TP=4 + online FP8 (or BF16) + official Qwen3.5-9B MTP-3 speculative decoding
# + async scheduling + prefix caching + optional universal task-agnostic system-prompt warmup.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0,1,2,3 MODEL_PATH=/path/to/NativeRUA-9B-RoboDojo-MTP \
#     bash scripts/robodojo_realtime/serve_vllm_realtime.sh

MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH=/path/to/NativeRUA-9B-RoboDojo-MTP}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3.5-9B}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-18280}"
TP_SIZE="${TP_SIZE:-4}"
QUANTIZATION="${QUANTIZATION:-fp8}"            # fp8 (fastest, ~516+ tok/s peak) or none (pure BF16, ~390+ tok/s)
MTP_STEPS="${MTP_STEPS:-3}"                    # 3 is optimal on TP=4 RTX 5090
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
MIN_PIXELS="${MIN_PIXELS:-65536}"
MAX_PIXELS="${MAX_PIXELS:-327680}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.88}"
SEED="${SEED:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
WARMUP_UNIVERSAL_PROMPT="${WARMUP_UNIVERSAL_PROMPT:-1}"

export TOKENIZERS_PARALLELISM=false
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

EXTRA_ARGS=()
if [ "$QUANTIZATION" != "none" ] && [ -n "$QUANTIZATION" ]; then
  EXTRA_ARGS+=(--quantization "$QUANTIZATION")
fi
if [ "$MTP_STEPS" -gt 0 ]; then
  EXTRA_ARGS+=(--speculative-config "{\"method\":\"qwen3_5_mtp\",\"num_speculative_tokens\":${MTP_STEPS}}")
fi

"$PYTHON_BIN" -u -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  --host "$HOST" --port "$PORT" \
  --served-model-name "$MODEL_NAME" \
  --tensor-parallel-size "$TP_SIZE" \
  --dtype bfloat16 --kv-cache-dtype auto \
  --attention-backend TRITON_ATTN \
  --mm-encoder-attn-backend TORCH_SDPA \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --seed "$SEED" \
  --limit-mm-per-prompt '{"image":16,"video":0}' \
  --mm-processor-kwargs "{\"min_pixels\":${MIN_PIXELS},\"max_pixels\":${MAX_PIXELS}}" \
  --chat-template-content-format openai \
  --enable-prefix-caching \
  --async-scheduling \
  --enable-auto-tool-choice \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder \
  --default-chat-template-kwargs '{"enable_thinking":true}' \
  "${EXTRA_ARGS[@]}" &
SERVER_PID=$!

cleanup() {
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# Wait for /health and optionally pre-populate the prefix cache with the task-agnostic system prompt.
for _ in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    if [ "$WARMUP_UNIVERSAL_PROMPT" = "1" ]; then
      "$PYTHON_BIN" - "$PORT" "$MODEL_NAME" << 'PY' || true
import json, sys, urllib.request
from nativerua.harness.prompts import system_prompt
from nativerua.adapters.robodojo.session import _ROBODOJO_TOOLS

port, model = sys.argv[1], sys.argv[2]
payload = {
    "model": model,
    "messages": [
        {"role": "system", "content": system_prompt("robodojo")},
        {"role": "user", "content": "Warmup check."},
    ],
    "tools": _ROBODOJO_TOOLS,
    "tool_choice": "auto",
    "temperature": 0.0,
    "max_tokens": 4,
    "chat_template_kwargs": {"enable_thinking": True},
}
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/chat/completions",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
)
urllib.request.urlopen(req, timeout=60).read()
print(f"[serve_vllm_realtime] Universal system-prompt prefix cache warmed on port {port}", flush=True)
PY
    fi
    break
  fi
  kill -0 "$SERVER_PID" 2>/dev/null || exit 1
  sleep 3
done

wait "$SERVER_PID"
