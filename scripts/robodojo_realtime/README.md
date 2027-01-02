# RoboDojo Real-time Evaluation & Pure-Inference Acceleration Guide

This folder documents how **Native-RUA-9B** is evaluated on **[RUA-Leaderboards: RoboDojo Real-time](https://littleor.github.io/RUA-Leaderboards/)** with **zero task-specific fine-tuning** (using the exact published frozen [`Good-Fellow/NativeRUA-9B-RoboDojo`](https://huggingface.co/Good-Fellow/NativeRUA-9B-RoboDojo) weights) and pure systems-level inference acceleration (**5.6×–6.3×** peak decode speedup on NVIDIA RTX 5090).

---

## 1. Harness Integration (`realtime.py` + `recorder.py`)

Set `spec["backend"]["rua_realtime"] = True` to advance the world while the model thinks. This also enables recording: the real-time wrapper needs the recorder to mark the waiting steps. Supply both paths below before resetting the episode. For recording alone, use `rua_record=True` without `rua_realtime`.

- `src/nativerua/adapters/robodojo/backend.py`: loads official RUA-Leaderboards `recorder.py` and `realtime.py` (via `backend.rua_recorder_path` / `backend.rua_realtime_path` or `RUA_RECORDER_PATH` / `RUA_REALTIME_PATH`) and exposes the `realtime_spend` RPC to advance the simulator at 25 Hz while the agent thinks.
- `src/nativerua/adapters/_common/worker.py`: registers `realtime_spend` in the native worker RPC table.
- `src/nativerua/adapters/robodojo/session.py`: adds `is_realtime` and `spend_realtime_wait()`.
- `src/nativerua/core/agent/loop.py` & `src/nativerua/harness/episode.py`: times every `model.ask(...)` call with `time.perf_counter()`, invokes `spend_realtime_wait` immediately upon reply, records `"waits"` in `events.jsonl`, and suppresses late tool calls if the episode ended while thinking.

---

## 2. Pure-Inference Acceleration Stack (Zero Fine-Tuning)

### Step 1: Graft the Official `Qwen3.5-9B` Lossless MTP Head (~487 MB)

```bash
python3 scripts/robodojo_realtime/graft_qwen35_mtp.py \
  --src ./checkpoints/NativeRUA-9B-RoboDojo \
  --dst ./checkpoints/NativeRUA-9B-RoboDojo-MTP
```

This Range-fetches only the 15 `mtp.*` tensors from `Qwen/Qwen3.5-9B` and symlinks the frozen `NativeRUA-9B-RoboDojo` weights. Because speculative decoding verifies every drafted token against the exact frozen target model, output fidelity is preserved with zero retraining.

### Step 2: Serve Dedicated `TP=4` FP8 + MTP-3 Replicas (1 Rollout per Replica)

On 8-GPU RTX 5090 nodes (two 4-GPU intra-NUMA groups: `0,1,2,3` and `4,5,6,7`), launch one exclusive `TP=4` replica per rollout:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
MODEL_PATH=./checkpoints/NativeRUA-9B-RoboDojo-MTP \
PORT=18280 \
TP_SIZE=4 \
QUANTIZATION=fp8 \
MTP_STEPS=3 \
bash scripts/robodojo_realtime/serve_vllm_realtime.sh
```

---

## 3. Serving Speed Ablation (Real Turn-0 Workloads on RTX 5090, `batch=1`)

Measured end-to-end on real Turn-0 RoboDojo requests (`16,550`-byte task-agnostic system prompt + 3× `640×480` RGB views + full tool schema, `vLLM 0.36.0`):

| Serving Configuration | Hardware per Rollout | `imitate` T0 (2,248 tok) | `make_kong` T0 (4,574 tok) | `match_conv` T0 (5,383 tok) | Effective Throughput |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Baseline BF16 (no MTP, no prefix cache) | `1 × RTX 5090` | 24.79 s | 49.75 s | 58.53 s | `91–92 tok/s` |
| BF16 + Suffix Speculative Decoding | `1 × RTX 5090` | 17.36 s | 28.13 s | 41.83 s | `129–163 tok/s` |
| Online FP8 (no MTP) | `1 × RTX 5090` | 16.85 s | 34.88 s | 40.22 s | `131–133 tok/s` |
| BF16 + Official MTP (`k=3`) | `1 × RTX 5090` | 11.97 s | 25.04 s | 29.88 s | `180–188 tok/s` |
| Online FP8 + Official MTP (`k=3`) | `1 × RTX 5090` | 8.94 s | 18.55 s | 22.51 s | `239–252 tok/s` |
| Online FP8 + Official MTP (`k=3`) | `2 × RTX 5090 (TP=2)` | 7.12 s | 16.65 s | 17.95 s | `275–317 tok/s` |
| Online FP8 + Official MTP (`k=3`) | `8 × RTX 5090 (TP=8)` | 7.04 s | 17.20 s | 17.97 s | `266–321 tok/s` (cross-NUMA) |
| Pure BF16 + Official MTP (`k=3`) | `4 × RTX 5090 (TP=4)` | 5.78 s | 13.42 s | 14.54 s | `341–390 tok/s` |
| **FP8 + MTP (`k=3`) + `--async-scheduling` + Universal Prefix Warmup** | **`4 × RTX 5090 (TP=4)`** | **5.28–5.59 s** | **11.3–13.3 s** | **12.9–14.2 s** | **Peak `516–572 tok/s` (`96.7%` prefix cache hit)** |

---

## 4. Official 250-Episode RoboDojo Real-time Results

Evaluated strictly 1:1 (one rollout per dedicated `TP=4` replica) across all 5 dynamic tasks × 50 layouts (250 episodes, `check.py`: `READY to upload`, 0 errors, 0 warnings):

| Task | Offline Ceiling (0s wait) | Unoptimized BF16 (25-ep probe) | **Accelerated Real-time (250 eps)** |
| :--- | :---: | :---: | :---: |
| `make_kong` | 100.0% / 100.0 | 100.0% / 100.0 | **100.0% / 100.0** (`50/50`) |
| `play_tic_tac_toe` | 64.0% / 88.5 | 80.0% / 90.0 | **64.0% / 88.5** (`32/50`) |
| `imitate_sorting_sequence` | 58.0% / 65.5 | 0.0% / 1.0 | **22.0% / 25.7** (`11/50`) |
| `match_and_pick_from_conveyor` | 50.0% / 50.0 | 0.0% / 0.0 | **0.0% / 0.0** (`0/50`) |
| `pick_from_conveyor_by_image` | 16.0% / 16.0 | 0.0% / 0.0 | **0.0% / 0.0** (`0/50`) |
| **Average (250 episodes)** | **57.6% / 64.0** | 36.0% / 38.2 | **37.2% SR / 42.8 Score** (`93/250`, median `0.81 s/turn`, `33.8 s/sample`) |
