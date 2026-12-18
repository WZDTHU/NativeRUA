#!/usr/bin/env bash
# One-command launcher for Native-RUA Pure-RGB Tianji Bimanual Operator (zero external detectors, zero depth).
# Safety default: ALLOW_MOTION=0 (read-only 3-camera + 7-DOF observation check; servos stay idle).
# Live motion (ALLOW_MOTION=1) uses hardware 7-axis joint-torque telemetry (`fb_joint_sToq`) + FCL self-collision
# + certified joint-region caps by default; set TIANJI_LOAD_PROTECTION (and optional TIANJI_NATIVE_GATE_CONFIG)
# only on stations equipped with wrist 6-axis F/T sensors or a commissioned joint-only native gate config.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../../.." && pwd)"

MODEL="${MODEL:-qwen35-9b-sft}"
VLLM_PORT="${VLLM_PORT:-18082}"
THINKING_POLICY="${THINKING_POLICY:-fast_reflect}"   # fast | fast_reflect | native_thinking
ALLOW_MOTION="${ALLOW_MOTION:-0}"                    # 0=read-only verification, 1=live actuation
MM_TOOL="${MM_TOOL:-1}"                              # 1=multimodal active-vision tool receipts
TASK="${TASK:-Inspect the three calibrated RGB views, use crop_zoom/epipolar_guide and triangulate() to locate the target landmarks in 3D, verify with project_check(), and finish.}"
SNAPSHOT_DIR="${SNAPSHOT_DIR:-}"
OUT_DIR="${OUT_DIR:-/tmp/tianji_rua_live_$(date +%Y%m%d_%H%M%S)}"
TIANJI_ROOT="${TIANJI_ROOT:-$HOME/tianji}"

PYTHON_BIN="${PYTHON_BIN:-${TIANJI_ROOT}/NativeRUA/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

echo "[tianji_rua] policy=$THINKING_POLICY model=$MODEL vllm=http://127.0.0.1:${VLLM_PORT}/v1 allow_motion=$ALLOW_MOTION"
echo "[tianji_rua] task=$TASK"
echo "[tianji_rua] out_dir=$OUT_DIR"

curl -sf --connect-timeout 3 "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null || {
  echo "ERROR: vLLM service not reachable on 127.0.0.1:${VLLM_PORT}." >&2
  exit 1
}

EXTRA_ARGS=(--thinking-policy "$THINKING_POLICY")
if [[ -n "$SNAPSHOT_DIR" ]]; then
  EXTRA_ARGS+=(--readonly-snapshot "$SNAPSHOT_DIR")
fi
if [[ "$ALLOW_MOTION" == "1" ]]; then
  EXTRA_ARGS+=(--allow-motion)
fi
if [[ "$MM_TOOL" == "0" ]]; then
  EXTRA_ARGS+=(--no-mm-tool)
fi

export TIANJI_ROOT TIANJI_RUA_ALLOW_MOTION="$ALLOW_MOTION" TIANJI_RUA_NO_MM_TOOL=0
PYTHONPATH="$REPO_ROOT/src" exec "$PYTHON_BIN" -u -m nativerua.adapters.tianji_robot.real_tianji_operator \
  --vllm-url "http://127.0.0.1:${VLLM_PORT}/v1" \
  --model "$MODEL" \
  --task "$TASK" \
  --out-dir "$OUT_DIR" \
  "${EXTRA_ARGS[@]}"
