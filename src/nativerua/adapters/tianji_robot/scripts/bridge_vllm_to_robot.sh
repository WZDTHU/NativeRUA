#!/usr/bin/env bash
# Single-port SSH bridge forwarding a remote GPU vLLM endpoint (:18082) to localhost and a robot host.
# Pure-RGB Zero-Detector mode: ONLY one model port is required (no external SAM3/YOLO server).
#
# Usage:
#   GPU_HOST=user@gpu-node ROBOT_HOST=user@robot-host bash bridge_vllm_to_robot.sh
# Optional env vars:
#   VLLM_PORT=18082  GPU_SSH_PORT=22  JUMP_HOST=""
set -euo pipefail

GPU_HOST="${GPU_HOST:?Set GPU_HOST (e.g. user@gpu-server)}"
ROBOT_HOST="${ROBOT_HOST:?Set ROBOT_HOST (e.g. user@robot-host)}"
GPU_SSH_PORT="${GPU_SSH_PORT:-22}"
JUMP_HOST="${JUMP_HOST:-}"
VLLM_PORT="${VLLM_PORT:-18082}"

OPTS=(-T -o BatchMode=yes -o Compression=no -o ExitOnForwardFailure=yes
      -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ConnectTimeout=8
      -o ControlMaster=no -o ControlPath=none)

GPU_EXTRA=()
if [[ -n "$JUMP_HOST" ]]; then
  GPU_EXTRA+=(-J "$JUMP_HOST")
fi

echo "[bridge] Forwarding ${GPU_HOST}:${VLLM_PORT} -> localhost:${VLLM_PORT} -> ${ROBOT_HOST}:${VLLM_PORT} ..."
ssh "${OPTS[@]}" -N \
  -L "127.0.0.1:${VLLM_PORT}:127.0.0.1:${VLLM_PORT}" \
  "${GPU_EXTRA[@]}" -p "$GPU_SSH_PORT" "$GPU_HOST" &
P1=$!

ssh "${OPTS[@]}" -N \
  -R "127.0.0.1:${VLLM_PORT}:127.0.0.1:${VLLM_PORT}" \
  "$ROBOT_HOST" &
P2=$!

trap 'kill "$P1" "$P2" 2>/dev/null || true' EXIT INT TERM
sleep 1
echo "[bridge] Ready! On ${ROBOT_HOST} run:"
echo "  ALLOW_MOTION=0 VLLM_PORT=${VLLM_PORT} bash src/nativerua/adapters/tianji_robot/scripts/launch_live_tianji.sh"
wait "$P1" "$P2"
