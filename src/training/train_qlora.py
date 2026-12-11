"""LoRA / QLoRA fine-tuning of Qwen2.5-1.5B-Instruct on the BiTexT chat splits.

Usage (on a GPU machine):
    # QLoRA: 4-bit NF4 base model + LoRA adapters
    python -m src.training.train_qlora --epochs 10 --output-dir models/qlora/qwen2.5-1.5b-support
    # LoRA: bf16 base model + LoRA adapters
    python -m src.training.train_qlora --no-4bit --epochs 10 --output-dir models/lora/qwen2.5-1.5b-support

Training time, peak GPU memory and the loss history are written to
<output-dir>/train_metrics.json for the LoRA vs QLoRA comparison.

Loss is computed on assistant tokens only; system and user turns are masked.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from src.config import MAX_SEQ_LENGTH, MODEL_NAME, PROJECT_ROOT, SEED

SPLITS_DIR = PROJECT_ROOT / "data" / "splits"


def load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def tokenize_example(tokenizer, messages: list[dict], max_len: int) -> dict | None:
    """Tokenize a chat and mask everything except the final assistant answer."""
    prompt_ids = tokenizer.apply_chat_template(
        messages[:-1], tokenize=True, add_generation_prompt=True
    )
    full_ids = tokenizer.apply_chat_template(messages, tokenize=True)
    if len(full_ids) > max_len:
        return None
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "labels": labels, "attention_mask": [1] * len(full_ids)}


class PadCollator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict]) -> dict:
        width = max(len(x["input_ids"]) for x in batch)
        out = {"input_ids": [], "labels": [], "attention_mask": []}
        for x in batch:
            pad = width - len(x["input_ids"])
            out["input_ids"].append(x["input_ids"] + [self.pad_id] * pad)
            out["labels"].append(x["labels"] + [-100] * pad)
            out["attention_mask"].append(x["attention_mask"] + [0] * pad)
        return {k: torch.tensor(v) for k, v in out.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--output-dir", default="models/qlora/qwen2.5-1.5b-support")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-train", type=int, default=None, help="Limit rows (smoke test)")
    parser.add_argument("--max-eval", type=int, default=500)
    parser.add_argument(
        "--no-4bit", action="store_true", help="Plain LoRA on a bf16 base model instead of QLoRA"
    )
    args = parser.parse_args()

    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    def build(split: str, limit: int | None) -> Dataset:
        rows = load_jsonl(SPLITS_DIR / f"{split}.jsonl", limit)
        encoded = [tokenize_example(tokenizer, r["messages"], MAX_SEQ_LENGTH) for r in rows]
        encoded = [e for e in encoded if e is not None]
        print(f"{split}: {len(encoded)} examples")
        return Dataset.from_list(encoded)

    train_ds = build("train", args.max_train)
    eval_ds = build("validation", args.max_eval)

    if args.no_4bit:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name, device_map="auto", torch_dtype=torch.bfloat16
        )
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    else:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name, quantization_config=bnb, device_map="auto", torch_dtype=torch.bfloat16
        )
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        bf16=True,
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=2,
        load_best_model_at_end=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch" if args.no_4bit else "paged_adamw_8bit",
        group_by_length=True,
        report_to="none",
        seed=SEED,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=PadCollator(tokenizer.pad_token_id),
    )
    checkpoints = sorted(Path(args.output_dir).glob("checkpoint-*"))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    trainer.train(resume_from_checkpoint=bool(checkpoints))
    train_seconds = time.time() - start
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    eval_metrics = trainer.evaluate()
    print("eval:", eval_metrics)

    metrics = {
        "mode": "lora" if args.no_4bit else "qlora",
        "epochs": args.epochs,
        "train_seconds": train_seconds,
        "resumed": bool(checkpoints),
        "peak_gpu_memory_gb": (
            torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else None
        ),
        "final_eval": eval_metrics,
        "log_history": trainer.state.log_history,
        "args": vars(args),
    }
    Path(args.output_dir, "train_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Adapter saved to {args.output_dir}")


if __name__ == "__main__":
    main()
