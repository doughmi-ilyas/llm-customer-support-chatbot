#!/usr/bin/env bash
# Serve the base model plus the LoRA and QLoRA adapters with vLLM (OpenAI-compatible API).
# Request `model` = "lora" or "qlora" for the adapters, or the base model name for the base.
#
# Needs a CUDA GPU:  pip install -r requirements-vllm.txt
# Env vars: PORT (default 8001), LORA, QLORA (local dir or Hugging Face repo id)
set -euo pipefail

MODEL="${MODEL_NAME:-Qwen/Qwen2.5-1.5B-Instruct}"
LORA="${LORA:-doughmi-ilyas/qwen2.5-1.5b-customer-support-lora}"
QLORA="${QLORA:-doughmi-ilyas/qwen2.5-1.5b-customer-support-qlora}"

exec vllm serve "$MODEL" \
  --host 0.0.0.0 --port "${PORT:-8001}" \
  --enable-lora --max-lora-rank 16 \
  --lora-modules "lora=$LORA" "qlora=$QLORA" \
  --max-model-len 1024 \
  --gpu-memory-utilization "${GPU_UTIL:-0.85}"
