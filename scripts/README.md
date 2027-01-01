# NativeRUA Scripts Guide

This directory contains clean, self-contained, environment-variable-driven scripts for every stage of the **NativeRUA** workflow (zero hardcoded cluster paths or credentials).

| Script | Purpose | Key Environment Variables |
| :--- | :--- | :--- |
| [`serve_vllm.sh`](serve_vllm.sh) | Launch a lossless BF16 `vLLM` OpenAI-compatible server for `Qwen3.5-9B`, `Qwen3.8-27B`, or `Qwen4-35B-A3B` | `MODEL_PATH`, `MODEL_NAME`, `PORT`, `TP_SIZE`, `MAX_MODEL_LEN`, `MAX_PIXELS`, `MODEL_FAMILY` |
| [`eval_libero.sh`](eval_libero.sh) | Run a Pure-RGB LIBERO / LIBERO-PRO / LIBERO-Plus episode via `nativerua.harness.run` | `CONFIG_PATH`, `MODEL_CONFIG`, `OUT_DIR`, `LIBERO_PYTHON`, `LIBERO_ROOT` |
| [`eval_robotwin.sh`](eval_robotwin.sh) | Run a Pure-RGB RoboTwin 2.0 episode via `nativerua.harness.run` | `CONFIG_PATH`, `MODEL_CONFIG`, `OUT_DIR` |
| [`eval_robodojo.sh`](eval_robodojo.sh) | Run a Pure-RGB RoboDojo evaluation via `nativerua.harness.run` | `CONFIG_PATH`, `MODEL_CONFIG`, `OUT_DIR`, `ROBODOJO_ROOT` |
| [`robodojo_realtime/`](robodojo_realtime/README.md) | Low-latency `TP=4` FP8 + official `Qwen3.5-9B` MTP-3 serving & RoboDojo Real-time integration (`graft_qwen35_mtp.py`, `serve_vllm_realtime.sh`) | `MODEL_PATH`, `TP_SIZE`, `QUANTIZATION`, `MTP_STEPS`, `RUA_RECORDER_PATH`, `RUA_REALTIME_PATH` |
| [`eval_tianji.sh`](eval_tianji.sh) | Run the Tianji pure-RGB bimanual inference adapter (`cpu-sim`, `snapshot`, `isaac-cat`, `isaac-ttt`, or live robot) | `BACKEND`, `VLLM_URL`, `MODEL_NAME`, `THINKING_POLICY`, `SNAPSHOT_DIR`, `ALLOW_MOTION` |
| [`run_demo2code.sh`](run_demo2code.sh) | Run Demo2Code trajectory-to-code synthesis or `qwen-check` dataset validation | `BENCHMARK`, `ACTION`, `DATA_DIR`, `OUT_DIR` |
| [`train_sft.sh`](train_sft.sh) | Launch multi-GPU FSDP/HSDP SFT (frozen ViT + think/code weighting + 1D Wasserstein-1 numeric loss) | `BASE_MODEL`, `DATA_INDEX`, `OUTPUT_DIR`, `NPROC_PER_NODE`, `LR`, `EPOCHS`, `MAX_PIXELS` |
| [`train_rl.sh`](train_rl.sh) | Run Guarded On-Policy RL (Dr.GRPO / Step-GRPO / GRPO / RLOO) with Schulman KL and synchronous SFT anchoring | `INIT_CKPT`, `SAMPLES_JSONL`, `OUTPUT_DIR`, `NPROC_PER_NODE`, `LR`, `KL_BETA`, `REF_MODEL_PATH`, `SFT_ANCHOR_WEIGHT`, `THINK_LOSS_WEIGHT`, `USE_TIS`, `DUAL_CLIP` |

---

## Resolution & Serving Presets

- **LIBERO** (`256×256` frames): `MAX_MODEL_LEN=32768`, `MAX_PIXELS=262144`, `NATIVERUA_PURE_RGB_NO_SEG_CARD=1`, `T=1.0`.
- **RoboTwin 2.0**: `MAX_MODEL_LEN=49152`, `MAX_PIXELS=262144`, `T=0.0`.
- **RoboDojo** (native `640×480` zero-resize): `MAX_MODEL_LEN=65536`, `MIN_PIXELS=65536`, **`MAX_PIXELS=327680`**, `T=0.0`.

## Typical End-to-End Flow

```bash
# Step 1: Start vLLM server (e.g., Qwen3.5-9B for RoboDojo native 640x480)
MODEL_PATH=/path/to/nativerua_robodojo_qwen35_9b_soup \
MODEL_NAME=Qwen/Qwen3.5-9B \
MAX_MODEL_LEN=65536 \
MAX_PIXELS=327680 \
PORT=18080 \
bash scripts/serve_vllm.sh

# Step 2: Run evaluation against the live vLLM endpoint
CONFIG_PATH=configs/robodojo.json \
MODEL_CONFIG=configs/model.qwen35-9b.json \
bash scripts/eval_robodojo.sh
```
