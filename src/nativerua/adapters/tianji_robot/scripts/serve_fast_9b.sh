#!/usr/bin/env bash
set -euo pipefail

# Supply the exact target used for the paired baseline and speculative benchmark.
: "${TARGET_MODEL:?Set TARGET_MODEL to the local Qwen3.5-9B checkpoint directory}"
args=(--host "${BIND_HOST:-127.0.0.1}" --port "${PORT:-18984}"
      --model "$TARGET_MODEL" --served-model-name "${SERVED_MODEL:-qwen35-9b-cpt}"
      --dtype bfloat16 --tensor-parallel-size 1 --max-model-len 32768
      --max-num-seqs 16 --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.85}"
      --seed 0 --limit-mm-per-prompt '{"image":20,"video":0}'
      --enable-prefix-caching --enable-chunked-prefill --mamba-cache-mode align
      --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder)
case "${SPEC_METHOD:-dflash}" in
  none) ;;
  dflash)
    : "${DRAFT_MODEL:?Set DRAFT_MODEL to the compatible Qwen3.5-9B DFlash directory}"
    config=$("${PYTHON:-python3}" - "$DRAFT_MODEL" <<'PY'
import json, sys
from pathlib import Path
draft = Path(sys.argv[1])
cfg = json.loads((draft / "config.json").read_text())
if not cfg.get("dflash_config") or not (draft / "model.safetensors").is_file():
    raise SystemExit("Expected a local DFlash configuration and weights")
print(json.dumps({"method": "dflash", "model": str(draft), "num_speculative_tokens": 7}))
PY
)
    args+=(--speculative-config "$config")
    ;;
  *) echo "SPEC_METHOD must be none or dflash" >&2; exit 2 ;;
esac
exec "${PYTHON:-python3}" -m vllm.entrypoints.openai.api_server "${args[@]}"
