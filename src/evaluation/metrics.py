"""Reference-based metrics for generated customer-support answers."""

from __future__ import annotations

import re
from collections import Counter

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def _tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def exact_match(prediction: str, reference: str) -> float:
    """Return 1.0 when the normalized strings are identical, otherwise 0.0."""
    return float(_normalize(prediction) == _normalize(reference))


def token_f1(prediction: str, reference: str) -> float:
    """Compute the SQuAD-style token overlap F1 between two strings."""
    prediction_tokens = _tokens(prediction)
    reference_tokens = _tokens(reference)

    if not prediction_tokens and not reference_tokens:
        return 1.0
    if not prediction_tokens or not reference_tokens:
        return 0.0

    common = Counter(prediction_tokens) & Counter(reference_tokens)
    matches = sum(common.values())
    if matches == 0:
        return 0.0

    precision = matches / len(prediction_tokens)
    recall = matches / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def evaluate_predictions(
    predictions: list[str], references: list[str]
) -> dict[str, float]:
    """Aggregate exact match and token F1 over parallel answer lists."""
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same length")
    if not predictions:
        return {"count": 0.0, "exact_match": 0.0, "token_f1": 0.0}

    exact_scores = [exact_match(p, r) for p, r in zip(predictions, references)]
    f1_scores = [token_f1(p, r) for p, r in zip(predictions, references)]
    return {
        "count": float(len(predictions)),
        "exact_match": sum(exact_scores) / len(exact_scores),
        "token_f1": sum(f1_scores) / len(f1_scores),
    }
