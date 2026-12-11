"""Tests for text normalization and dataset cleaning."""

import pandas as pd
import pytest

from src.data.clean import clean_dataframe
from src.data.text import has_placeholder, normalize_text, word_count


def test_normalize_text_collapses_whitespace_and_quotes():
    raw = "  I\u2019d like   a refund  "
    assert normalize_text(raw) == "I'd like a refund"


def test_normalize_text_replaces_curly_double_quotes():
    assert normalize_text("\u201crefund\u201d") == '"refund"'


def test_normalize_text_limits_blank_lines():
    assert normalize_text("a\n\n\n\nb") == "a\n\nb"


def test_has_placeholder_and_word_count():
    assert has_placeholder("Change my {{Account Type}}")
    assert not has_placeholder("Change my account")
    assert word_count("how do I get a refund") == 6


def test_clean_dataframe_normalizes_deduplicates_and_drops_empty_rows():
    df = pd.DataFrame(
        [
            {
                "instruction": "  How do I get\u2019 a refund? ",
                "response": "Contact support.",
                "category": "REFUND",
                "intent": "get_refund",
            },
            {
                "instruction": "How do I get' a refund?",
                "response": "Contact support.",
                "category": "REFUND",
                "intent": "get_refund",
            },
            {
                "instruction": "",
                "response": "Empty question.",
                "category": "REFUND",
                "intent": "get_refund",
            },
        ]
    )

    cleaned = clean_dataframe(df)

    assert len(cleaned) == 1
    assert cleaned.loc[0, "instruction"] == "How do I get' a refund?"
    assert cleaned.loc[0, "response"] == "Contact support."


def test_clean_dataframe_rejects_missing_columns():
    with pytest.raises(ValueError, match="Missing required columns"):
        clean_dataframe(pd.DataFrame({"instruction": ["hi"]}))
