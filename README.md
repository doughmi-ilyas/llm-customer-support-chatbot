# LLM Customer Support Chatbot

Fine-tuning and evaluation workspace for a customer-support assistant built on
[Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) and the
[BiTexT customer support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset).

The project starts with data exploration, cleaning and tokenization, then fine-tunes
the model with LoRA and QLoRA and compares them against the base model.

🤗 **Fine-tuned models on Hugging Face:**
[LoRA adapter](https://huggingface.co/doughmi-ilyas/qwen2.5-1.5b-customer-support-lora) ·
[QLoRA adapter (4-bit)](https://huggingface.co/doughmi-ilyas/qwen2.5-1.5b-customer-support-qlora)

## Dataset

The raw BiTexT dataset contains **26,872** instruction/response pairs covering
**11 categories** (account, order, refund, payment, shipping, ...) and **27 intents**.
Responses use `{{placeholders}}` that a production system would fill with customer
data.

The cleaned dataset has **24,274** rows after normalization and deduplication, with
a stratified **80/10/10** split:

| Split | Rows |
| --- | --- |
| Train | 19,419 |
| Validation | 2,427 |
| Test | 2,428 |

Conversations longer than 512 tokens (Qwen chat template) are dropped. The raw
dataset, cleaned CSV and generated splits are committed under `data/` so the
notebooks run without downloading anything.

## Project layout

```text
.
├── data/
│   ├── raw/                # Hugging Face dataset saved to disk
│   ├── processed/          # bitext_clean.csv
│   └── splits/             # train/validation/test JSONL + DatasetDict
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_transformers_and_base_model.ipynb
├── src/
│   ├── config.py           # env-driven paths, model and prompt settings
│   ├── data/               # cleaning, normalization, stratified splitting
│   ├── evaluation/         # exact match, token F1, BLEU, ROUGE, BERTScore
│   ├── inference/          # chat prompt + generation wrapper, vLLM client
│   ├── api/                # FastAPI service (/health, /chat)
│   └── training/           # LoRA / QLoRA fine-tuning (train_qlora.py)
├── scripts/
│   ├── generate_base_predictions.py
│   ├── serve_vllm.sh       # vLLM: base model + LoRA + QLoRA adapters
│   ├── evaluate_adapters.py  # base vs LoRA vs QLoRA: BLEU, ROUGE, BERTScore
│   └── vast_onstart.sh     # Vast.ai GPU setup: train LoRA + QLoRA, then serve
├── tests/                  # pytest suite (metrics, text cleaning, API)
├── app/                    # Streamlit demo UI
├── docker/                 # Dockerfiles for the API and the UI
├── docker-compose.yml      # API + UI in one command
└── models/                 # LoRA / QLoRA adapters (weights git-ignored)
```

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env  # optional, sensible defaults are built in
```

Run the tests:

```bash
pytest
```

The tests use a stubbed model, so they run without torch or a GPU. GitHub Actions runs them and a secret scan on every push and pull request.

Rebuild the cleaned dataset and splits from the raw files:

```bash
python -m src.data.clean
python -m src.data.split
```

Generate answers with the base model for 50 test conversations:

```bash
python scripts/generate_base_predictions.py --num-examples 50
```

Predictions and latency numbers are written to `results/` (git-ignored).

## Fine-tuning

`src/training/train_qlora.py` fine-tunes Qwen2.5-1.5B-Instruct with PEFT. The same
script runs both methods:

```bash
pip install -r requirements.txt -r requirements-train.txt

# LoRA: bf16 base model + LoRA adapters
python -m src.training.train_qlora --no-4bit --epochs 10 --output-dir models/lora/qwen2.5-1.5b-support

# QLoRA: 4-bit NF4 base model (double quantization, bf16 compute) + LoRA adapters
python -m src.training.train_qlora --epochs 10 --output-dir models/qlora/qwen2.5-1.5b-support
```

The loss is computed on assistant tokens only (system and user turns are masked).
Validation loss is evaluated every 200 steps on 500 validation conversations and the
best checkpoint is kept at the end. Each run writes `train_metrics.json` (training
time, peak GPU memory, full loss history) next to the adapter.

| Hyperparameter | Value |
| --- | --- |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| Target modules | q, k, v, o, gate, up, down projections |
| Trainable parameters | 18.5M (1.18% of 1.56B) |
| Epochs | 10 (12,140 steps) |
| Effective batch size | 16 (8 × 2 gradient accumulation) |
| Learning rate | 2e-4, cosine schedule, 3% warmup |
| Max sequence length | 512 |
| Optimizer | AdamW (LoRA) / paged AdamW 8-bit (QLoRA) |

### LoRA results

Trained on 1× RTX 4090 (24 GB) rented on Vast.ai.

| Metric | LoRA |
| --- | --- |
| Training time (10 epochs) | 1 h 39 min |
| Peak GPU memory | 10.3 GB |
| Best validation loss | **0.597** (epoch 3, step 3,600) |
| Final training loss | 0.125 |

| Epoch | 1 | 2 | **3** | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Train loss | 0.733 | 0.589 | **0.534** | 0.484 | 0.425 | 0.356 | 0.285 | 0.223 | 0.182 |
| Validation loss | 0.658 | 0.600 | **0.597** | 0.611 | 0.621 | 0.678 | 0.777 | 0.921 | 1.044 |

Validation loss is lowest around epoch 3, then rises while the training loss keeps
falling: the model overfits the highly templated Bitext answers after 2–3 epochs.
The published adapter is the best checkpoint (epoch 3), not the last epoch.

### QLoRA results

Same data, hyperparameters, seed and GPU as LoRA; the frozen base model is loaded in
4-bit NF4 with double quantization (bf16 compute) and trained with paged AdamW 8-bit.

| Epoch | 1 | 2 | **3** | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Train loss | 0.755 | 0.596 | **0.539** | 0.484 | 0.419 | 0.343 | 0.265 | 0.200 | 0.157 | 0.137 |
| Validation loss | 0.670 | 0.606 | **0.603** | 0.617 | 0.634 | 0.693 | 0.808 | 0.973 | 1.108 | 1.179 |

### LoRA vs QLoRA

| | LoRA | QLoRA |
| --- | --- | --- |
| Base model during training | bf16 | 4-bit NF4 + double quantization |
| Optimizer | AdamW | paged AdamW 8-bit |
| Training time (10 epochs) | **1 h 39 min** | 2 h 28 min (+50%) |
| Peak GPU memory | 10.3 GB | **9.6 GB** (−7%) |
| Best validation loss | **0.597** (epoch 3) | 0.603 (epoch 3) |
| Adapter size | 74 MB | 74 MB |
| Hugging Face | [lora](https://huggingface.co/doughmi-ilyas/qwen2.5-1.5b-customer-support-lora) | [qlora](https://huggingface.co/doughmi-ilyas/qwen2.5-1.5b-customer-support-qlora) |

![LoRA vs QLoRA loss](https://huggingface.co/doughmi-ilyas/qwen2.5-1.5b-customer-support-qlora/resolve/main/lora_vs_qlora.png)

- **Quality is practically the same**: the 4-bit base costs only +0.006 validation loss.
- **QLoRA is ~50% slower**, because the 4-bit weights are de-quantized on every forward and backward pass.
- **The memory saving is small (−0.7 GB)** for a 1.5B model: 4-bit cuts the base weights from about
  3.1 GB to about 1.2 GB, but with batch size 8 × 512 tokens most memory goes to activations.
  QLoRA matters for larger models (7B+), whose bf16 weights would not fit on one consumer GPU.
- **Both overfit after epoch 3**; each published adapter is its best checkpoint (step 3600).

### Use the model

```python
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

repo = "doughmi-ilyas/qwen2.5-1.5b-customer-support-lora"
model = AutoPeftModelForCausalLM.from_pretrained(repo, torch_dtype="auto", device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(repo)

messages = [{"role": "user", "content": "How can I get a refund for my order?"}]
ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
out = model.generate(ids, max_new_tokens=256)
print(tokenizer.decode(out[0][ids.shape[-1]:], skip_special_tokens=True))
```

Serve it locally as an API:

```bash
ADAPTER_PATH=models/qlora/qwen2.5-1.5b-support uvicorn src.api.server:app --host 0.0.0.0 --port 8000
curl -X POST localhost:8000/chat -H "Content-Type: application/json" -d '{"message": "Where is my order?"}'
```

### Demo UI (Streamlit)

Start the API, then the UI:

```bash
pip install -r requirements-app.txt
streamlit run app/streamlit_app.py   # http://localhost:8501, API_URL defaults to http://localhost:8000
```

The sidebar shows server status, a max-token slider and example questions. Each answer
shows the number of generated tokens and the latency. Pick the backend in the sidebar:
**FastAPI** (one adapter) or **vLLM** (choose base, `lora` or `qlora` per question to
compare them side by side).

### vLLM serving

[vLLM](https://docs.vllm.ai) serves the base model once and both adapters on top of it
through an OpenAI-compatible API (continuous batching, much higher throughput than
the plain `transformers` server):

```bash
pip install -r requirements-vllm.txt     # needs a CUDA GPU (Linux)
scripts/serve_vllm.sh                    # http://localhost:8001/v1
curl localhost:8001/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "qlora", "messages": [{"role": "user", "content": "Where is my order?"}]}'
```

`model` is `lora`, `qlora`, or `Qwen/Qwen2.5-1.5B-Instruct` for the base model.
`LORA` / `QLORA` env vars point to other adapters (local path or Hugging Face repo id).
`src/inference/vllm_client.py` is a small Python client used by the Streamlit UI.

### Docker

```bash
docker compose up --build                  # API on :8000, UI on :8501, needs the NVIDIA Container Toolkit
docker compose --profile vllm up --build   # also starts vLLM on :8001
```

The API image serves the published QLoRA adapter from Hugging Face by default; set
`ADAPTER_PATH` (a local path or a repo id) to serve another one. `ADAPTER_PATH` is
also accepted by `uvicorn src.api.server:app` outside Docker.

### Training on Vast.ai

`scripts/vast_onstart.sh` is the on-start script for a Vast.ai instance
(image `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel`, port `8000` exposed). It clones
this repo, trains LoRA then QLoRA (`EPOCHS`, default 10), skips adapters that are
already trained, resumes from checkpoints after a restart, and starts the API on
port 8000.

## Notebooks

- **01_data_exploration** — profiles the raw data, checks missing values, duplicates
  and placeholder consistency, compares classical, BPE and WordPiece tokenization,
  then builds the chat-formatted splits.
- **02_transformers_and_base_model** — implements scaled dot-product and multi-head
  attention from scratch, visualizes causal masks, sinusoidal encodings and RoPE,
  inspects the Qwen2.5 architecture, and benchmarks the base model on test samples.

## Evaluation

`src/evaluation/metrics.py` provides exact match and token-level F1 against the
reference answers, and `src/evaluation/text_metrics.py` adds corpus BLEU, ROUGE-1/2/L
and BERTScore. These are proxies, not a substitute for human review: support answers
can be correct while wording differs, and overlap metrics reward copying the
reference style.

Compare the base model with both adapters on test conversations (GPU recommended):

```bash
pip install -r requirements.txt -r requirements-train.txt -r requirements-eval.txt
python scripts/evaluate_adapters.py --num-examples 200
```

It writes `results/adapter_comparison.json` (metrics and latency per model),
`results/adapter_predictions.csv` (answers side by side) and `results/human_review.csv`
(a blank 1-5 rating sheet for manual review).

## Configuration

All paths and model settings come from `src/config.py`, optionally overridden through
`.env`:

| Variable | Default |
| --- | --- |
| `MODEL_NAME` | `Qwen/Qwen2.5-1.5B-Instruct` |
| `MAX_SEQ_LENGTH` | `512` |
| `SEED` | `42` |
| `RAW_DATA_PATH` | `data/raw/bitext-customer-support` |
| `SPLITS_PATH` | `data/splits/bitext-chat` |
| `RESULTS_PATH` | `results` |

## Roadmap

- [x] Data exploration, cleaning and stratified splits
- [x] Base-model baseline and generation utilities
- [x] LoRA / QLoRA fine-tuning pipeline (`src/training`)
- [x] LoRA adapter trained for 10 epochs and published on Hugging Face
- [x] QLoRA adapter trained for 10 epochs, published and compared with LoRA
- [x] Evaluation tooling: base vs LoRA vs QLoRA (BLEU, ROUGE, BERTScore, human review sheet)
- [x] FastAPI service (`src/api`)
- [x] Streamlit demo UI (`app`)
- [x] vLLM serving (base + both adapters)
- [x] Docker images and compose file

## License

Dataset use is subject to the BiTexT dataset license. Code is provided for learning
and experimentation.
