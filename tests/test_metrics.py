"""Tests for the reference-based evaluation metrics."""

import pytest

from src.evaluation.metrics import evaluate_predictions, exact_match, token_f1


def test_exact_match_ignores_case_and_extra_whitespace():
    assert exact_match("  Cancel  my order ", "cancel my order") == 1.0
    assert exact_match("cancel order", "cancel my order") == 0.0


def test_token_f1_handles_partial_overlap():
    assert token_f1("cancel my order", "cancel my order") == 1.0
    assert token_f1("cancel order", "cancel my order") == pytest.approx(0.8)
    assert token_f1("hello", "goodbye") == 0.0


def test_token_f1_handles_empty_strings():
    assert token_f1("", "") == 1.0
    assert token_f1("refund", "") == 0.0


def test_evaluate_predictions_aggregates_scores():
    scores = evaluate_predictions(
        ["cancel my order", "where is my parcel"],
        ["cancel my order", "where is my package"],
    )
    assert scores["count"] == 2
    assert scores["exact_match"] == 0.5
    assert 0 < scores["token_f1"] < 1


def test_evaluate_predictions_requires_matching_lengths():
    with pytest.raises(ValueError):
        evaluate_predictions(["a"], [])
