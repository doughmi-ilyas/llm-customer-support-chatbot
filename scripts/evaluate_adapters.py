"""Compare the base model with the LoRA and QLoRA adapters on the test split.

Usage (GPU recommended):
    pip install -r requirements.txt -r requirements-train.txt -r requirements-eval.txt
    python scripts/evaluate_adapters.py --num-examples 200 \
        --adapter lora=doughmi-ilyas/qwen2.5-1.5b-customer-support-lora \
        --adapter qlora=doughmi-ilyas/qwen2.5-1.5b-customer-support-qlora

Writes to results/: adapter_comparison.json (metrics), adapter_predictions.csv
(all answers side by side) and human_review.csv (blank sheet for manual rating).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from datasets import load_from_disk

from src.config import MODEL_NAME, RESULTS_PATH, SEED, SPLITS_PATH
from src.evaluation.metrics import evaluate_predictions
from src.evaluation.text_metrics import all_scores
from src.inference.generate import SupportGenerator

DEFAULT_ADAPTERS = [
    "lora=doughmi-ilyas/qwen2.5-1.5b-customer-support-lora",
    "qlora=doughmi-ilyas/qwen2.5-1.5b-customer-support-qlora",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=SPLITS_PATH)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_PATH)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument(
        "--adapter", action="append", metavar="NAME=PATH_OR_REPO",
        help="Adapter to evaluate (repeatable). Defaults to the two published adapters.",
    )
    parser.add_argument("--num-examples", type=int, default=200)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--human-review-size", type=int, default=20)
    parser.add_argument("--no-bertscore", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args(argv)


def load_variant(model_name: str, adapter: str | None) -> SupportGenerator:
    generator = SupportGenerator.from_pretrained(model_name)
    if adapter:
        from peft import PeftModel

        generator.model = PeftModel.from_pretrained(generator.model, adapter).merge_and_unload()
        generator.model.eval()
    return generator


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    variants = {"base": None}
    for spec in args.adapter or DEFAULT_ADAPTERS:
        name, _, path = spec.partition("=")
        if not path:
            raise SystemExit(f"--adapter must look like NAME=PATH_OR_REPO, got {spec!r}")
        variants[name] = path

    test_split = load_from_disk(str(args.splits))["test"]
    sample = test_split.shuffle(seed=args.seed).select(range(min(args.num_examples, len(test_split))))
    questions, references = list(sample["instruction"]), list(sample["response"])

    predictions: dict[str, list[str]] = {}
    metrics: dict[str, dict] = {}
    for name, adapter in variants.items():
        print(f"== {name} ({adapter or MODEL_NAME})")
        generator = load_variant(args.model, adapter)
        results = []
        for index, question in enumerate(questions, start=1):
            results.append(generator.generate(question, max_new_tokens=args.max_new_tokens))
            if index % 20 == 0:
                print(f"  {index}/{len(questions)}")
        predictions[name] = [r.text for r in results]
        metrics[name] = {
            **evaluate_predictions(predictions[name], references),
            **all_scores(predictions[name], references, with_bertscore=not args.no_bertscore),
            "avg_latency_s": sum(r.latency_s for r in results) / len(results),
            "avg_new_tokens": sum(r.new_tokens for r in results) / len(results),
        }
        del generator
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except ImportError:
            pass

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "adapter_comparison.json").write_text(json.dumps(metrics, indent=2))

    frame = pd.DataFrame(
        {"instruction": questions, "category": sample["category"], "intent": sample["intent"],
         "reference": references, **{f"{name}_answer": preds for name, preds in predictions.items()}}
    )
    frame.to_csv(args.output_dir / "adapter_predictions.csv", index=False)

    review = frame.head(args.human_review_size).copy()
    for name in predictions:
        review[f"{name}_rating_1to5"] = ""
    review["notes"] = ""
    review.to_csv(args.output_dir / "human_review.csv", index=False)

    print(pd.DataFrame(metrics).T.round(3).to_string())
    print(f"Saved results to {args.output_dir}")


if __name__ == "__main__":
    main()
