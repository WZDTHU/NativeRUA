#!/usr/bin/env bash
set -euo pipefail

# Generic Pure-RGB RoboDojo evaluation runner via nativerua.harness.run.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
CONFIG_PATH="${CONFIG_PATH:-$REPO_ROOT/configs/robodojo.json}"
MODEL_CONFIG="${MODEL_CONFIG:-$REPO_ROOT/configs/model.qwen35-9b.json}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/runs/robodojo_eval_$(date +%Y%m%d_%H%M%S)}"

export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

exec "$PYTHON_BIN" -m nativerua.harness.run \
  --config "$CONFIG_PATH" \
  --model-config "$MODEL_CONFIG" \
  --out "$OUT_DIR"
