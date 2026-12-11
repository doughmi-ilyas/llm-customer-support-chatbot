"""Create stratified train/validation/test splits for chat fine-tuning."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import CHAT_COLUMNS, MAX_SEQ_LENGTH, MODEL_NAME, SEED, SPLITS_PATH
from src.data.clean import add_chat_messages


def stratified_split(
    df: pd.DataFrame,
    validation_size: float = 0.1,
    test_size: float = 0.1,
    seed: int = SEED,
) -> dict[str, pd.DataFrame]:
    """Split a DataFrame into train/validation/test, stratified by intent."""
    if not 0 < validation_size < 1 or not 0 < test_size < 1:
        raise ValueError("validation_size and test_size must be between 0 and 1")
    if validation_size + test_size >= 1:
        raise ValueError("validation_size + test_size must be smaller than 1")

    holdout_size = validation_size + test_size
    stratify = df["intent"] if "intent" in df.columns and df["intent"].nunique() > 1 else None

    train_df, holdout_df = train_test_split(
        df, test_size=holdout_size, stratify=stratify, random_state=seed
    )
    test_share = test_size / holdout_size
    holdout_stratify = (
        holdout_df["intent"]
        if "intent" in holdout_df.columns and holdout_df["intent"].nunique() > 1
        else None
    )
    validation_df, test_df = train_test_split(
        holdout_df, test_size=test_share, stratify=holdout_stratify, random_state=seed
    )

    return {
        "train": train_df.reset_index(drop=True),
        "validation": validation_df.reset_index(drop=True),
        "test": test_df.reset_index(drop=True),
    }


def filter_by_length(
    df: pd.DataFrame,
    tokenizer,
    max_seq_length: int = MAX_SEQ_LENGTH,
) -> pd.DataFrame:
    """Drop conversations whose chat template exceeds ``max_seq_length``."""
    if max_seq_length <= 0:
        return df

    lengths = df["messages"].map(
        lambda messages: len(tokenizer.apply_chat_template(messages, tokenize=True))
    )
    return df.loc[lengths <= max_seq_length].reset_index(drop=True)


def save_splits(
    splits: dict[str, pd.DataFrame],
    output_dir: Path | str = SPLITS_PATH.parent,
    arrow_name: str = "bitext-chat",
) -> dict[str, Path]:
    """Write JSONL files and a Hugging Face DatasetDict for every split."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {}
    for name, frame in splits.items():
        path = output / f"{name}.jsonl"
        frame.to_json(path, orient="records", lines=True, force_ascii=False)
        written[name] = path

    from datasets import Dataset, DatasetDict

    columns = [column for column in CHAT_COLUMNS if column in splits["train"].columns]
    dataset = DatasetDict(
        {
            name: Dataset.from_pandas(frame[columns].reset_index(drop=True), preserve_index=False)
            for name, frame in splits.items()
        }
    )
    dataset.save_to_disk(str(output / arrow_name))
    written["dataset"] = output / arrow_name
    return written


def load_cleaned(path: Path | str) -> pd.DataFrame:
    """Load the cleaned CSV produced by :mod:`src.data.clean`."""
    return pd.read_csv(path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", default=None)
    parser.add_argument("--output-dir", type=Path, default=SPLITS_PATH.parent)
    parser.add_argument("--max-seq-length", type=int, default=MAX_SEQ_LENGTH)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    from src.config import PROCESSED_DATA_PATH

    args = parse_args(argv)
    input_path = args.input or PROCESSED_DATA_PATH
    df = add_chat_messages(load_cleaned(input_path))

    if args.max_seq_length > 0:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        df = filter_by_length(df, tokenizer, args.max_seq_length)

    splits = stratified_split(df, seed=args.seed)
    written = save_splits(splits, args.output_dir)

    for name in ("train", "validation", "test"):
        print(f"{name}: {len(splits[name])} rows -> {written[name]}")
    print(f"DatasetDict -> {written['dataset']}")


if __name__ == "__main__":
    main()
