<div align="center">

# Native-RUA: Learning to Use Robots Beyond Action Policies

[![arXiv](https://img.shields.io/badge/arXiv-2612.28879-b31b1b.svg)](https://arxiv.org/abs/2612.28879)
[![Project Page](https://img.shields.io/badge/Project-Page-0ea5e9.svg)](https://wzdthu.github.io/NativeRUA/)
[![GitHub](https://img.shields.io/badge/GitHub-WZDTHU%2FNativeRUA-181717?logo=github)](https://github.com/WZDTHU/NativeRUA)
[![HF Models](https://img.shields.io/badge/HuggingFace-Model%20Collection-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/collections/Good-Fellow/nativerua)
[![HF Dataset](https://img.shields.io/badge/HuggingFace-NativeRUA--Dataset-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/datasets/Good-Fellow/NativeRUA-Dataset)
[![Native-RUA-9B on the RUA Leaderboard](https://raw.githubusercontent.com/Littleor/RUA-Leaderboards/badges/robodojo/nativerua-9b.svg)](https://littleor.github.io/RUA-Leaderboards/robodojo/model/nativerua-9b/)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

<p align="center">
  <img src="assets/teaser.png" alt="Native-RUA Teaser" width="100%">
</p>

</div>

**Native-RUA** applies data-driven post-training to a single open-weight vision-language model (`Qwen3.5-9B`) to unify **3D spatial perception, online reasoning, and closed-loop physical control from pure RGB inputs**—without external segmentation models (e.g., SAM 3), depth sensors, frozen low-level policies, or per-task skills.

---

## Overview

<p align="center">
  <img src="assets/fig_paradigm.png" alt="Paradigm Comparison" width="96%">
</p>

Unlike short-horizon action policies (VLAs / WAMs) or zero-shot modular frameworks, **Native-RUA** models manipulation in its native spatiotemporal structure through three coupled mechanisms:

1. **Factorized 3D Spatial Grounding**: The VLM localizes 2D target pixels on pure-RGB views via coordinate-grid pointing or local crop inspection, while calibrated camera geometry lifts them into metric 3D object anchors via multi-view ray triangulation and support-plane projection with 2D reprojection verification.
2. **Object-Relative 3D Trajectory Modeling**: Generated Python code expresses multi-step motions (hovering, grasping, lifting, placing) as 3D offsets and orientations anchored to measured object positions rather than fixed workspace coordinates or unreferenced step deltas.
3. **Event-Bounded Execution & Episodic Memory**: Each Python cell chains a variable-duration subgoal that halts immediately on contact stalls, slips, or empty grasps for closed-loop visual re-alignment, paired with a state-versioned episode archive, persistent sandbox variables, and 32k bounded context projection.

<p align="center">
  <img src="assets/fig_framework.png" alt="Native-RUA Framework" width="96%">
</p>

---

## Released Checkpoints & Dataset

All BF16 model weights (`Qwen3.5-9B`, frozen ViT, Pure-RGB, `depth=False`, `skills=False`) and curated training datasets are publicly hosted on HuggingFace ([Native-RUA Collection](https://huggingface.co/collections/Good-Fellow/nativerua)). All three benchmark checkpoints share the same Stage-1 initialization ([`NativeRUA-9B-CPT`](https://huggingface.co/Good-Fellow/NativeRUA-9B-CPT)) and undergo separate benchmark-specific Stage 2–3 post-training (rather than a single final weight evaluated across all three benchmarks):

### Model Checkpoints

| Checkpoint | Stage / Backbone | Benchmark & Protocol | Key Performance Summary | Serving Config |
| :--- | :--- | :--- | :--- | :--- |
| [**`NativeRUA-9B-CPT`**](https://huggingface.co/Good-Fellow/NativeRUA-9B-CPT) | Stage-1 CPT (`Qwen3.5-9B`) | Shared initialization for all downstream SFT & RL stages | Cross-benchmark robot-code & 127k CoT VQA continual pre-training (1 epoch, frozen ViT) | Base init for `scripts/train_sft.sh` |
| [**`NativeRUA-9B-RoboDojo`**](https://huggingface.co/Good-Fellow/NativeRUA-9B-RoboDojo) | Stage-2 SFT + Balanced RSFT Consolidation & Weight Soup | **RoboDojo** (all 42 bimanual tasks, 3 seeds / 6,300 eps) | **52.9% SR / 61.7 Score** (4-Dim w/o Open) · **51.3% SR / 59.8 Score** (5-Dim Macro; **50.1%** episode-micro `3,155/6,300`)<br>Gen `41.6` · Prec **`66.5`** · Long **`46.8`** · Mem `56.6` · Open `44.8` | `T=0.0`, `max_model_len=65536` |
| [**`NativeRUA-9B-RoboTwin`**](https://huggingface.co/Good-Fellow/NativeRUA-9B-RoboTwin) | Clean-Only 4-Round SFT + Guarded Step-GRPO (`KL=0.055`, `SFT-Anchor=0.22`) | **RoboTwin 2.0** (all 50 bimanual tasks, 100 seeds: `9,751/10,000` valid after excluding 249 upstream SAPIEN scene-init failures) | **70.8%** Clean (`4,886` valid) · **55.6%** Zero-Shot Rand. (`4,865` valid) · **63.2%** Avg. (0/50 zero-SR tasks) | `T=0.0`, `max_model_len=49152` |
| [**`NativeRUA-9B-Libero`**](https://huggingface.co/Good-Fellow/NativeRUA-9B-Libero) | Visual-Grid SFT + 14-Round Guarded Step-GRPO (`KL=0.06→0.055`, `SFT-Anchor=0.20→0.22`) | **LIBERO Series** (19,930 official eps: Standard 2k `inits 0–49`, unseen `0–9` = `95.3%` + PRO 7.9k + Plus 10k) | **95.8%** LIBERO-2k (`Spatial 95.4 / Object 99.2 / Goal 95.8 / Long 92.6`)<br>**74.2%** LIBERO-PRO (7.9k) · **83.3%** LIBERO-Plus (10k) · **84.4%** 3-Bench Avg. | `T=1.0`, `max_model_len=32768` |

### Open-Source Dataset

| Dataset | Link | Contents |
| :--- | :--- | :--- |
| **`NativeRUA-Dataset`** | [Good-Fellow/NativeRUA-Dataset](https://huggingface.co/datasets/Good-Fellow/NativeRUA-Dataset) | Stage-1 CPT corpus (cross-benchmark robot code + CoT VQA), Stage-2 SFT curated Pure-RGB Visual-Grid / Demo2Code trajectories across **RoboDojo**, **RoboTwin 2.0** (clean-only), and **LIBERO**, plus RoboDojo training layout pools. |

### Download via HuggingFace CLI

```bash
pip install -U "huggingface_hub[cli]"

# Download a specific checkpoint (e.g., NativeRUA-9B-RoboDojo / RoboTwin / Libero / CPT)
huggingface-cli download Good-Fellow/NativeRUA-9B-CPT      --local-dir ./checkpoints/NativeRUA-9B-CPT
huggingface-cli download Good-Fellow/NativeRUA-9B-RoboDojo --local-dir ./checkpoints/NativeRUA-9B-RoboDojo
huggingface-cli download Good-Fellow/NativeRUA-9B-RoboTwin --local-dir ./checkpoints/NativeRUA-9B-RoboTwin
huggingface-cli download Good-Fellow/NativeRUA-9B-Libero   --local-dir ./checkpoints/NativeRUA-9B-Libero

# Download the open-source training dataset
huggingface-cli download --repo-type dataset Good-Fellow/NativeRUA-Dataset --local-dir ./data/NativeRUA-Dataset
```

---

## Main Results (Pure-RGB, `depth=False`, `skills=False`, Single 9B Backbone)

### 1. RoboDojo (All 42 Bimanual Tasks, 3 Seeds / 6,300 Official Episodes)

| Method | Gen. | Prec. | Long | Mem. | Open | **w/o Open (SR / Score)** | **All 5-Dim (SR / Score)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\pi_{0.5}$ (VLA) | 8.2 | 5.5 | 14.7 | 4.6 | 1.7 | 8.2 / 13.8 | 6.9 / 11.4 |
| Era0 (Top VLA) | **41.7** | 36.1 | 39.7 | 56.3 | 19.2 | 43.4 / 49.8 | 38.6 / 43.8 |
| WorldScape Policy 2.5 (WAM) | 36.4 | 36.0 | 27.8 | 62.2 | 17.8 | 40.6 / 48.6 | 36.1 / 42.5 |
| Logic-S0.5 (Top WAM) | 39.3 | 37.3 | 44.9 | 67.0 | 23.2 | 47.2 / 54.5 | 42.4 / 48.4 |
| GPT-6 Astra (`uni-robot-agent`, 252 eps) | 31.9 | 20.8 | 39.6 | **80.6** | **60.4** | 43.2 / 49.2 | 46.7 / 51.9 |
| DeepSeek-V4.1-Flash (552B, Zero-Shot, Same Interface) | 16.3 | 6.7 | 12.6 | 50.0 | 39.6 | 21.4 / 28.6 | 25.0 / 31.3 |
| PEAR (27B, 256k, 540 eps) | -- | -- | -- | -- | -- | -- | 5.5 / -- |
| [**NativeRUA-9B-RoboDojo**](https://huggingface.co/Good-Fellow/NativeRUA-9B-RoboDojo) **(Ours, 32k)** | 41.6 | **66.5** | **46.8** | 56.6 | 44.8 | **52.9 / 61.7** | **51.3 / 59.8** |

### 2. RoboTwin 2.0 (All 50 Bimanual Tasks, Clean-Only Training, 100-Seed Eval)

| Method | Modality | External Modules | Clean (%) | Zero-Shot Rand. (%) | **Avg. (%)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $\pi_{0.5}$ (VLA, Clean-Only) | RGB | None | 70.7 | 46.0 | 58.3 |
| OLA-Geo (WAM, Clean-Only) | RGB | None | **83.0** | 33.6 | 58.3 |
| RoboHarness-RL (9B, Clean-Only) | RGB-D | SAM 3, GraspNet | 44.0 | 38.0 | 41.0 |
| nanoAstra-9B (Direct Primitives) | RGB | None | -- | 17.8 | -- |
| [**NativeRUA-9B-RoboTwin**](https://huggingface.co/Good-Fellow/NativeRUA-9B-RoboTwin) **(Ours, Clean-Only)** | **RGB** | **None** | 70.8 | **55.6** | **63.2** |

### 3. LIBERO Series (19,930 Episodes: Standard 2k + Zero-Shot PRO 7.9k + Zero-Shot Plus 10k)

| Method | Size / Ctx | Spatial | Object | Goal | Long | LIBERO Avg. | LIBERO-PRO (7.9k) | LIBERO-Plus (10k) | **3-Bench Avg.** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| OpenVLA-OFT | 7B | 97.6 | 98.4 | 97.9 | 94.5 | 97.1 | 23.3 | 69.6 | 63.3 |
| $\pi_{0.5}$ | 3B | **98.8** | 98.2 | **98.0** | 92.4 | **96.9** | 53.3 | **85.7** | 78.6 |
| PEAR | 27B / 256k | 85.8 | 97.0 | 61.4 | 53.2 | 74.4 | 62.1 | 62.2 | 66.2 |
| [**NativeRUA-9B-Libero**](https://huggingface.co/Good-Fellow/NativeRUA-9B-Libero) **(Ours)** | **9B / 32k** | 95.4 | **99.2** | 95.8 | **92.6** | 95.8 | **74.2** | 83.3 | **84.4** |

### 4. Real-World Bimanual Deployment (Tianji Marvin M6, Pure RGB, Zero Depth)

<p align="center">
  <img src="assets/fig_real_demos.png" alt="Real-World Dual-Arm Demos" width="88%">
</p>

Operating purely from 3 calibrated RGB cameras on a 14-DoF Tianji Marvin M6 robot at sub-second per-call latency, **Native-RUA-9B** performs contact-probed 28-stroke drawing, occluded memory-ordered manipulation, midair bimanual pen capping, and live human-interactive tic-tac-toe.

### 5. [RUA-Leaderboards](https://littleor.github.io/RUA-Leaderboards/) Public Submissions & Evaluation Provenance

Full verified rollouts (turn-by-turn model traces, camera images, USD scenes, and PhysX/MuJoCo states for interactive 3D replay) have been submitted to **[Littleor/RUA-Leaderboards](https://github.com/Littleor/RUA-Leaderboards)** as **independent public evaluation runs** separate from the paper's 3-seed / 19,930-episode tables above:

| Board | Episodes | Reported Result | Public Trace & Replay Dataset |
| :--- | :---: | :---: | :--- |
| [**LIBERO**](https://littleor.github.io/RUA-Leaderboards/libero/) | 2,000 (independent rerun, `T=1.0`) | **94.8% SR** (`1,895 / 2,000`; unseen `inits 0–9`: `376 / 400 = 94.0%`) | [`Good-Fellow/nativerua-9b-libero-eval-results`](https://huggingface.co/datasets/Good-Fellow/nativerua-9b-libero-eval-results) |
| [**RoboDojo**](https://littleor.github.io/RUA-Leaderboards/robodojo/model/nativerua-9b/) | 2,100 (independent 1-seed rerun) | **46.8% micro SR / 55.5 Score** (`983 / 2,100`; 5-Dim Macro `47.3% / 56.0`; 4-Dim w/o Open `48.3% / 56.7`) | [`Good-Fellow/nativerua-9b-robodojo-eval-results`](https://huggingface.co/datasets/Good-Fellow/nativerua-9b-robodojo-eval-results) |
| [**RoboDojo Real-time**](https://littleor.github.io/RUA-Leaderboards/) | 250 (25 Hz continuous world) | **37.2% SR / 42.8 Score** (`93 / 250`; median `0.81 s/turn`, `33.8 s/sample`) | [`Good-Fellow/nativerua-9b-robodojo-realtime-eval-results`](https://huggingface.co/datasets/Good-Fellow/nativerua-9b-robodojo-realtime-eval-results) · [Serving Guide](scripts/robodojo_realtime/README.md) |

> **Provenance note on Paper vs. RUA-Leaderboards numbers (same released checkpoints):**
> - **RoboDojo (`51.3%` paper 3-seed vs. `46.8%` leaderboard 1-seed):** The paper reports the 3-seed, 6,300-episode **5-dimension equal-weighted macro average** (`50.93% / 51.25% / 51.57%`, mean `51.25 ± 0.32%`; episode-weighted micro average `3,155 / 6,300 = 50.08%`, `1,047 / 1,053 / 1,055` successes per seed) evaluated on the pre-update RoboDojo environment. The later `RUA-Leaderboards` 1-seed submission (`983 / 2,100`) differs for four measured reasons: (1) **aggregation metric** (`-0.5 pp`: episode-weighted micro `46.8%` vs. 5-dim macro `47.3%`, as 12 `Generalization` tasks carry 600 episodes); (2) **upstream RoboDojo commit `c178b386` scoring rule changes** (e.g., stricter `play_Xylophone` mallet-center functional-bbox check); (3) **pure-URDF compliance update** (`jammed=0.90`, removing fitted base offsets without retraining the 9B weights, lowering `Memory` from `55.0%` to `45.3%`, notably `swap_blocks` `100% → 52%`); and (4) **`261 / 2,100` (12.4%) `1800 s` wall-clock timeouts** caused by running 96 concurrent simulation workers against a single 8-GPU vLLM server (`~67 s/action`).
> - **LIBERO (`95.8%` paper vs. `94.8%` leaderboard):** Both evaluate the identical released `Good-Fellow/NativeRUA-9B-Libero` (`Step-GRPO r14`) checkpoint under official stochastic `T=1.0` sampling across all 2,000 standard episodes (`inits 0–49`, with `10–45` used in demonstration conversion and `46–49` in validation; strictly unseen `inits 0–9` scores `95.3%` in the paper and `94.0%` in the independent leaderboard rerun).
> - **RoboTwin 2.0 denominators:** Of 10,000 planned episodes (5,000 clean + 5,000 randomized at `seed >= 100000`), 249 upstream SAPIEN scene-initialization failures (114 clean, 135 randomized) are excluded from the valid denominators (`4,886` clean and `4,865` randomized), while all model errors and timeouts count strictly as failures.

---

## Repository Structure

```text
NativeRUA/
├── assets/                     # Report figures
├── configs/                    # Clean benchmark & model configs (libero, robotwin, robodojo, behavior, qwen35-9b)
├── docs/                       # Architecture & Robot SDK API reference
├── prompts/                    # Pure-RGB system prompts (uniform 6-file format across all 5 benchmarks)
├── scripts/                    # Ready-to-use serving, evaluation, Demo2Code, SFT, and RL scripts (see scripts/README.md)
├── src/nativerua/
│   ├── core/                   # Agent loop, persistent Python sandbox, OpenAI/vLLM client, memory
│   ├── harness/                # Episode runner, bounded 32k context projector, budgets, reporting
│   ├── robot/                  # Unified Robot Capabilities SDK, IK/motion controllers, pure-RGB geometry
│   └── adapters/               # Benchmark & hardware adapters:
│       ├── _common/            # Shared worker/IPC/single-arm infrastructure
│       ├── libero/             # LIBERO / LIBERO-PRO / LIBERO-Plus
│       ├── robotwin/           # RoboTwin 2.0 (with kinematics table_z estimation)
│       ├── robodojo/           # Isolated pure-RGB RoboDojo stack (clean/ & xpl/)
│       ├── tianji_robot/       # Tianji Marvin M6 pure-RGB bimanual inference & safety gate
│       ├── behavior/           # BEHAVIOR-1K
│       └── robocasa/           # RoboCasa
├── projects/
│   ├── d2c/                    # Demo2Code trajectory-to-code synthesis & validation
│   ├── sft/                    # Minimal FSDP/HSDP SFT (frozen ViT + 1D Wasserstein-1 numeric loss)
│   └── rl/                     # Minimal Guarded On-Policy RL (Gate-A, Dr.GRPO / Step-GRPO)
└── tools/                      # GPU evidence & guarded runner utilities
```

---

## Environment Setup

Because the physics simulators, `vLLM` serving engine, and `FSDP2/HSDP` training stack have incompatible CUDA / `torch` / `transformers` dependency pins, we recommend creating **separate Conda environments** by role. All versions below are verified end-to-end on Linux (`x86_64`, NVIDIA CUDA 12.8+):

### 1. Core Harness & LIBERO Environment (`nativerua-libero`, Python 3.12)

Runs the core `nativerua` orchestrator, sandboxed Python worker, LIBERO / LIBERO-PRO / LIBERO-Plus evaluation, and LIBERO Demo2Code:

```bash
conda create -n nativerua-libero python=3.12 -y
conda activate nativerua-libero

# Clone & install NativeRUA
git clone https://github.com/WZDTHU/NativeRUA.git
cd NativeRUA
pip install -e ".[test,xpolicylab]"

# PyTorch + MuJoCo / Robosuite / LIBERO dependencies
pip install torch==2.9.1 mujoco==3.5.0 robosuite==1.4.0 bddl==1.0.1 easydict==1.9 \
  gym==0.25.2 imageio==2.37.2 h5py==3.15.1 openai httpx

# Clone LIBERO / LIBERO-PRO and install in editable mode
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/LIBERO
pip install -e third_party/LIBERO --no-deps

# Headless EGL rendering (required on GPU servers without an X display)
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
```

### 2. RoboTwin 2.0 Simulator Environment (`nativerua-robotwin`, Python 3.10 / 3.11)

Used as the simulator backend subprocess (`backend.python` in `configs/robotwin.json`) and for RoboTwin Demo2Code:

```bash
conda create -n nativerua-robotwin python=3.11 -y
conda activate nativerua-robotwin

# Follow official RoboTwin 2.0 installation (PyTorch + SAPIEN 3 + cuRobo + h5py)
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
pip install sapien==3.0.0b1 h5py pyyaml opencv-python-headless Pillow scipy

# Clone RoboTwin 2.0, install cuRobo, and download official embodiment/object assets
git clone https://github.com/RoboTwin-Platform/RoboTwin.git third_party/RoboTwin
cd third_party/RoboTwin
# Install cuRobo & download assets (embodiments, objects, background_texture) per RoboTwin 2.0 README,
# and render curobo_left.yml / curobo_right.yml inside assets/embodiments/aloha-agilex/.
# Also install NativeRUA into this env if running RoboTwin Demo2Code directly:
pip install -e /path/to/NativeRUA --no-deps
```

> **Note:** On headless nodes, set `VK_ICD_FILENAMES` / `VK_DRIVER_FILES` to your NVIDIA Vulkan ICD JSON (e.g., `/usr/share/vulkan/icd.d/nvidia_icd.json`).

### 3. RoboDojo Simulator Environment (`nativerua-robodojo`, Python 3.11)

Used as the Isaac Sim / IsaacLab simulator backend subprocess (`backend.python` in `configs/robodojo.json`) and for RoboDojo Visual-Grid Demo2Code:

```bash
conda create -n nativerua-robodojo python=3.11 -y
conda activate nativerua-robodojo

# Install PyTorch (cu128), Isaac Sim / IsaacLab, and official RoboDojo per RoboDojo README
pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
# Install isaacsim / isaaclab and clone RoboDojo:
#   git clone https://github.com/RoboDojo/RoboDojo.git third_party/RoboDojo
pip install -e /path/to/NativeRUA --no-deps

export OMNI_KIT_ACCEPT_EULA=YES
```

### 4. vLLM Serving Environment (`nativerua-serve`, Python 3.12)

Keep `vLLM` isolated from the training environment so serving upgrades do not break FSDP2/HSDP training:

```bash
conda create -n nativerua-serve python=3.12 -y
conda activate nativerua-serve

# Qwen3.5 hybrid Gated-DeltaNet + GQA requires recent vLLM + transformers + FlashInfer
pip install "vllm>=0.11.0" "transformers>=5.0" flashinfer-python fastapi uvicorn httpx
```

### 5. Multi-GPU CPT / SFT / RL Training Environment (`nativerua-train`, Python 3.12)

Runs Stage-1 CPT, Stage-2 SFT (`projects/sft/train_sft.py`), and Stage-3 Guarded On-Policy RL (`projects/rl/train_rl.py`) via PyTorch FSDP2/HSDP:

```bash
conda create -n nativerua-train python=3.12 -y
conda activate nativerua-train

pip install "torch>=2.10.0" "transformers>=5.0" safetensors Pillow numpy pyyaml
# Recommended fast linear-attention kernels for Qwen3.5 Gated-DeltaNet layers:
pip install triton causal-conv1d flash-linear-attention
pip install -e /path/to/NativeRUA --no-deps
```

---

## Quick Start

### 1. Serve a Checkpoint & Evaluate

Download released checkpoints and datasets from the [HuggingFace Collection](https://huggingface.co/collections/Good-Fellow/nativerua), update `configs/model.qwen35-9b.json` and the benchmark config under `configs/` with your local simulator paths, then run via [`scripts/`](scripts/README.md):

```bash
# 1) Serve BF16 checkpoint via vLLM (in nativerua-serve env)
MODEL_PATH=/path/to/nativerua-9b MODEL_NAME=Qwen/Qwen3.5-9B PORT=18080 bash scripts/serve_vllm.sh

# 2) Run closed-loop Pure-RGB evaluation (in nativerua-libero env)
export OPENAI_API_KEY=EMPTY
bash scripts/eval_libero.sh        # LIBERO / LIBERO-PRO / LIBERO-Plus
bash scripts/eval_robotwin.sh      # RoboTwin 2.0
bash scripts/eval_robodojo.sh      # RoboDojo
bash scripts/eval_tianji.sh        # Tianji real-robot / snapshot / sim inference
```

### 2. Demo2Code Data Curation

```bash
# Inspect options for LIBERO, RoboTwin 2.0, or RoboDojo Demo2Code
BENCHMARK=libero bash scripts/run_demo2code.sh --help
BENCHMARK=robotwin bash scripts/run_demo2code.sh --help
BENCHMARK=robodojo bash scripts/run_demo2code.sh --help
```

### 3. Training (CPT / SFT / Guarded On-Policy RL)

Stage-1 CPT and Stage-2 SFT share the same FSDP2/HSDP trainer (`projects/sft/train_sft.py`); set `NUM_WEIGHT=0.0` for CPT and `NUM_WEIGHT=0.25` to enable the 1D Wasserstein-1 numerical token loss for SFT:

```bash
# Stage-1 CPT / Stage-2 SFT (in nativerua-train env)
BASE_MODEL=/path/to/Qwen3.5-9B DATA_INDEX=/path/to/index.json OUTPUT_DIR=./runs/sft \
  THINK_WEIGHT=0.6 NUM_WEIGHT=0.25 bash scripts/train_sft.sh

# Stage-3 Guarded On-Policy RL: record rollouts via proxy.py -> build_round.py -> train_rl.sh
# (supports Schulman KL via KL_BETA & synchronous SFT anchor mixing via SFT_ANCHOR_WEIGHT)
INIT_CKPT=./runs/sft/epoch-2 REF_MODEL_PATH=./runs/sft/epoch-2 \
  SAMPLES_JSONL=./runs/rl_round/samples.jsonl OUTPUT_DIR=./runs/rl \
  KL_BETA=0.055 SFT_ANCHOR_WEIGHT=0.22 THINK_LOSS_WEIGHT=0.60 USE_TIS=0 DUAL_CLIP=0 \
  bash scripts/train_rl.sh
```

See [`scripts/README.md`](scripts/README.md) for all environment variables and presets, and [`src/nativerua/adapters/tianji_robot/README.md`](src/nativerua/adapters/tianji_robot/README.md) for real-robot Tianji Marvin M6 deployment.

---

## Citation

If you find Native-RUA useful in your research, please cite our paper ([arXiv:2612.28879](https://arxiv.org/abs/2612.28879)):

```bibtex
@misc{wang2026nativerualearninguserobots,
  title={Native-RUA: Learning to Use Robots Beyond Action Policies},
  author={Zidong Wang and Bolun Wang and Zile Wang and Runjia Qian and Guanjie Chen and Fan Xie and Xiaoyang Tang and Yaokun Li and Yuhan Zhou and Xingyu Lai and Zeyu Lu and Xiangyuan Xue and Fan Wu and Yunyi Li and Zexiang Liu and Fei Kang and Mengyin An and Yaohui Wang and Wanli Ouyang and Yang Liu and Yangguang Li},
  year={2026},
  eprint={2612.28879},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2612.28879},
}
```

---

## License

This project is released under the [Apache License 2.0](LICENSE). See [`NOTICE`](NOTICE) for third-party attributions.
