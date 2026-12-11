#!/usr/bin/env bash
# On-start script for a Vast.ai instance (image: pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel).
# Clones the repo, fine-tunes the LoRA and QLoRA adapters, then serves one on port 8000.
# Safe to re-run: finished adapters are skipped and interrupted runs resume from checkpoints.
#
# Env vars: EPOCHS (default 10), SERVE (qlora|lora, default qlora), BRANCH (default main)
set -euo pipefail

cd /workspace
[ -d llm-customer-support-chatbot ] || git clone -b "${BRANCH:-main}" https://github.com/doughmi-ilyas/llm-customer-support-chatbot.git
cd llm-customer-support-chatbot
git pull --ff-only || true

pip install -q -r requirements.txt -r requirements-train.txt 2>&1 | tail -5
# pip may upgrade torch; the image's torchvision then breaks transformers imports (unused here)
pip uninstall -y -q torchvision torchaudio || true

EPOCHS="${EPOCHS:-10}"
LORA=models/lora/qwen2.5-1.5b-support
QLORA=models/qlora/qwen2.5-1.5b-support

if [ ! -f "$LORA/train_metrics.json" ]; then
  python -m src.training.train_qlora --no-4bit --epochs "$EPOCHS" --output-dir "$LORA" 2>&1 | tee -a train_lora.log
fi
if [ ! -f "$QLORA/train_metrics.json" ]; then
  python -m src.training.train_qlora --epochs "$EPOCHS" --output-dir "$QLORA" 2>&1 | tee -a train_qlora.log
fi

if [ "${SERVE:-qlora}" = "lora" ]; then ADAPTER="$LORA"; else ADAPTER="$QLORA"; fi
ADAPTER_PATH="$ADAPTER" nohup uvicorn src.api.server:app --host 0.0.0.0 --port 8000 > api.log 2>&1 &
echo "Training done. API started on :8000 with $ADAPTER"
