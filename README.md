# LLM Customer Support Chatbot

Fine-tuning and evaluation workspace for a customer-support assistant built on
[Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) and the
[BiTexT customer support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset).

The project starts with data exploration, cleaning and tokenization, then compares
the base model against a fine-tuned adapter on held-out conversations.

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
│   ├── evaluation/         # exact match and token F1 metrics
│   ├── inference/          # chat prompt + generation wrapper
│   ├── api/                # (planned) serving layer
│   └── training/           # (planned) LoRA / QLoRA fine-tuning
├── scripts/
│   └── generate_base_predictions.py
├── tests/                  # pytest suite
├── app/                    # (planned) demo UI
├── configs/                # (planned) training configs
├── docker/                 # (planned) container setup
└── models/                 # (planned) LoRA / QLoRA adapters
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

## Notebooks

- **01_data_exploration** — profiles the raw data, checks missing values, duplicates
  and placeholder consistency, compares classical, BPE and WordPiece tokenization,
  then builds the chat-formatted splits.
- **02_transformers_and_base_model** — implements scaled dot-product and multi-head
  attention from scratch, visualizes causal masks, sinusoidal encodings and RoPE,
  inspects the Qwen2.5 architecture, and benchmarks the base model on test samples.

## Evaluation

`src/evaluation/metrics.py` provides exact match and token-level F1 against the
reference answers. These are cheap proxies for regression tracking, not a substitute
for human review: support answers can be correct while wording differs, and token
overlap rewards copying the reference style.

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
- [ ] QLoRA fine-tuning pipeline (`src/training`, `models/qlora`)
- [ ] Adapter evaluation against the base model
- [ ] FastAPI service (`src/api`) and demo UI (`app`)
- [ ] Docker image and deployment docs

## License

Dataset use is subject to the BiTexT dataset license. Code is provided for learning
and experimentation.
