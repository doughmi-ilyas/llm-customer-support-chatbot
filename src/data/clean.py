"""Clean the raw BiTexT customer-support dataset.

The script mirrors notebook ``01_data_exploration.ipynb``: it normalizes the
text columns, removes empty and duplicate rows, and writes a tidy CSV that the
split step can consume.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Mapping

import pandas as pd

from src.config import PROCESSED_DATA_PATH, RAW_DATA_PATH, REQUIRED_COLUMNS, SYSTEM_PROMPT, TEXT_COLUMNS
from src.data.text import normalize_text


def load_raw(path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the Hugging Face dataset saved on disk as a DataFrame."""
    from datasets import load_from_disk

    dataset = load_from_disk(str(path))
    split_name = "train" if "train" in dataset else list(dataset.keys())[0]
    return dataset[split_name].to_pandas()


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize text, drop empty rows and remove duplicate conversations."""
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    cleaned = df.copy()
    for column in TEXT_COLUMNS:
        cleaned[column] = cleaned[column].map(normalize_text)

    cleaned = cleaned.dropna(subset=list(TEXT_COLUMNS))
    cleaned = cleaned[(cleaned["instruction"] != "") & (cleaned["response"] != "")]
    cleaned = cleaned.drop_duplicates(subset=["instruction", "response"])

    # The same question can be asked for different intents, but not twice for
    # the same intent with different casing.
    instruction_key = cleaned["instruction"].str.lower()
    cleaned = (
        cleaned.assign(_instruction_key=instruction_key)
        .drop_duplicates(subset=["_instruction_key", "intent"])
        .drop(columns="_instruction_key")
    )

    return cleaned.reset_index(drop=True)


def build_messages(row: Mapping[str, object], system_prompt: str = SYSTEM_PROMPT) -> list[dict[str, str]]:
    """Turn a single dataset row into a chat-formatted message list."""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": str(row["instruction"])},
        {"role": "assistant", "content": str(row["response"])},
    ]


def add_chat_messages(df: pd.DataFrame, system_prompt: str = SYSTEM_PROMPT) -> pd.DataFrame:
    """Attach a ``messages`` column with the chat template for every row."""
    messages = [build_messages(row, system_prompt) for row in df.to_dict("records")]
    return df.assign(messages=messages)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-path", type=Path, default=RAW_DATA_PATH)
    parser.add_argument("--output", type=Path, default=PROCESSED_DATA_PATH)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    raw = load_raw(args.raw_path)
    cleaned = clean_dataframe(raw)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    output_columns = [column for column in REQUIRED_COLUMNS if column in cleaned.columns]
    if "flags" in cleaned.columns:
        output_columns.append("flags")
    cleaned[output_columns].to_csv(args.output, index=False)

    print(f"Raw rows: {len(raw)}")
    print(f"Cleaned rows: {len(cleaned)}")
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
