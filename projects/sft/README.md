# Supervised Fine-Tuning (`projects/sft`)

Clean multimodal HSDP SFT / CPT pipeline for Native-RUA (`Qwen3.5-9B` and compatible VLMs).

## Files
- `prepare.py` — Validate, filter, and format raw Demo2Code / rollout episodes into SFT JSONL.
- `build_index.py` — Build token-budgeted training manifests and shard indices.
- `dataset.py` — Multimodal trajectory dataset & vision-language collator (with rolling image window).
- `chat_dataset.py` — Chat-template message formatter shared with `projects/rl`.
- `wasserstein_number_loss.py` — Optional Wasserstein numerical-token loss for continuous coordinates.
- `train_sft.py` — Multi-node PyTorch FSDP2/HSDP SFT & CPT trainer (`torchrun`).

## Quickstart
See [`scripts/train_sft.sh`](../../scripts/train_sft.sh).
