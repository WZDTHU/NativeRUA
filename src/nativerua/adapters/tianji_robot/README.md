# Tianji Robot Adapter (`nativerua.adapters.tianji_robot`)

Pure-RGB, zero-external-detector, safety-gated bimanual inference adapter for the **Tianji Marvin M6** dual 7-DOF robot (plus deterministic CPU table simulation and Isaac Sim gateway backends).

## Architecture

- **Zero External Detectors & Zero Depth (`active_vision.py`, `scene_geometry.py`, `host_runtime.py`)**:
  - Calibrated 3-camera RGB views (`head`, `left_wrist`, `right_wrist`) with `80px/40px` coordinate grids, active `crop_zoom()` (preserving original full-frame `(u, v)` indices), Brown-Conrady `epipolar_guide()`, `project_check()`, and `refine_local_moment()`.
  - Closed-form multi-view ray `triangulate()` (`theta_min=1.0°`, cheirality, `<=3.0px` reprojection gate, dual-arm self-occlusion mask), SVD `fit_plane()`, and `plane_point()`.
- **Bimanual Safety State Machine (`command_gate.py`, `policy_cell.py`)**:
  - Shared monotonic `state_version`, idempotent `command_id` ledger, cross-arm swept-volume clearance checks, non-mutating `dry_run` pre-checks, 7-axis joint-torque probing (`contact_expected`), and 4-state receipts (`completed / rejected / protective_stop / outcome_unknown`) with mandatory `HOLD` latch until fresh `capture()`.
  - Persistent Python sandbox (`policy_cell.py`): `move()` accepts only host-signed live `PointEstimate` handles plus bounded object-relative offsets.
- **Serving & Context Management (`epoch_context.py`, `qwen_client.py`, `run_agent.py`)**:
  - Append-only 32k prefix-cached epoch context with multimodal tool receipts and rollover recovery.
  - Supports `thinking_policy` in `{"fast", "fast_reflect", "native_thinking"}`.
- **Backends (`backends/`)**:
  - `real_tianji.py`: Read-only snapshot bridge (`RealTianjiSnapshotBackend`) and live Tianji robot backend (`RealTianjiLiveBackend`, 7-axis joint-torque guard).
  - `sim_table.py`: Deterministic pure-Python CPU simulation table (`SimTableBackend`).
  - `isaac_gateway.py`: HTTP bridge to Isaac Sim task gateways (`IsaacGatewayBackend`).

## Quick Start (Inference Only)

### 1. Run Pure-RGB Unit Tests

```bash
PYTHONPATH=src pytest tests/tianji_robot
```

### 2. Run Simulated or Snapshot Closed-Loop Inference

```bash
# Deterministic CPU table simulation
python -m nativerua.adapters.tianji_robot \
  --backend cpu-sim \
  --vllm-url http://127.0.0.1:18082/v1 \
  --model Qwen/Qwen3.5-9B \
  --thinking-policy fast_reflect

# Read-only real-robot calibrated 3-camera snapshot verification (zero actuation)
python -m nativerua.adapters.tianji_robot \
  --backend snapshot \
  --snapshot-dir /path/to/tianji_snapshot \
  --vllm-url http://127.0.0.1:18082/v1
```

### 3. Live Tianji Robot Deployment

```bash
# 1) Serve the checkpoint with vLLM
bash src/nativerua/adapters/tianji_robot/scripts/serve_fast_9b.sh

# 2) Optional: reverse-tunnel vLLM to the robot station
bash src/nativerua/adapters/tianji_robot/scripts/bridge_vllm_to_robot.sh

# 3) Launch read-only dry run first (ALLOW_MOTION=0), then live execution (ALLOW_MOTION=1)
ALLOW_MOTION=0 bash src/nativerua/adapters/tianji_robot/scripts/launch_live_tianji.sh
```
