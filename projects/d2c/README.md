# Demo2Code & Trajectory Collectors (`projects/d2c`)

Data synthesis pipelines converting offline demonstrations and rule/visual-grid rollouts into multi-turn Native-RUA SFT trajectories.

## Structure
- `demo2code/` — Shared compilation, replay, integrity sealing, Qwen VLM formatting, and evaluation helpers (`compile.py`, `dataset.py`, `evaluate.py`, `integrity.py`, `qwen.py`, `replay.py`).
- `demo2code/libero/` — LIBERO Demo2Code pipeline (`source.py`, `baseline.py`, `compile.py`, `replay.py`, `feedback.py`, `quality.py`).
- `demo2code/robotwin/` — RoboTwin 2.0 Demo2Code pipeline (`catalog.py`, `archive.py`, `native.py`, `baseline.py`, `restore.py`, `compile.py`, `replay.py`, `dataset.py`, `export.py`).
- `demo2code/robodojo/` — RoboDojo data synthesis:
  - Core Demo2Code (`split_guard.py`, `task_ir.py`, `grounding.py`, `derive.py`, `export_robodojo_sft.py`, `hot_runner.py`).
  - `visual_grid/` — Pure-RGB Visual-Grid collector, quality gate, and SFT exporter (`worker.py`, `client.py`, `hot_backend.py`, `gate.py`, `oracle_hook.py`, `export_sft.py`, `handlers.py`).

## Quickstart
See [`scripts/run_demo2code.sh`](../../scripts/run_demo2code.sh).
