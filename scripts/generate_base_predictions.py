"""Generate base-model answers for a sample of the test split."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from datasets import load_from_disk

from src.config import MAX_SEQ_LENGTH, MODEL_NAME, RESULTS_PATH, SEED, SPLITS_PATH
from src.inference.generate import SupportGenerator


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=SPLITS_PATH)
    parser.add_argument("--output", type=Path, default=RESULTS_PATH / "base_model_predictions.csv")
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--num-examples", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_SEQ_LENGTH)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    test_split = load_from_disk(str(args.splits))["test"]
    num_examples = min(args.num_examples, len(test_split))
    sample = test_split.shuffle(seed=args.seed).select(range(num_examples))

    generator = SupportGenerator.from_pretrained(args.model)
    rows = []
    for index, example in enumerate(sample, start=1):
        result = generator.generate(
            example["instruction"], max_new_tokens=args.max_new_tokens
        )
        rows.append(
            {
                "instruction": example["instruction"],
                "category": example["category"],
                "intent": example["intent"],
                "reference": example["response"],
                "prediction": result.text,
                "new_tokens": result.new_tokens,
                "latency_s": result.latency_s,
                "tokens_per_second": result.tokens_per_second,
            }
        )
        print(f"[{index}/{num_examples}] {example['intent']} ({result.latency_s:.1f}s)")

    frame = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)

    print(f"Average latency: {frame['latency_s'].mean():.2f}s")
    print(f"Average throughput: {frame['tokens_per_second'].mean():.1f} tok/s")
    print(f"Predictions saved to: {args.output}")


if __name__ == "__main__":
    main()
