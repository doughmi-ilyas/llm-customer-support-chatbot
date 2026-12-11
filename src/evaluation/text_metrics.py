"""Corpus-level BLEU, ROUGE and (optional) BERTScore for generated answers."""

from __future__ import annotations


def bleu_score(predictions: list[str], references: list[str]) -> float:
    """Corpus BLEU (sacrebleu, 0-100)."""
    from sacrebleu.metrics import BLEU

    return BLEU().corpus_score(predictions, [references]).score


def rouge_scores(predictions: list[str], references: list[str]) -> dict[str, float]:
    """Mean ROUGE-1/2/L F-measure (0-1)."""
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    for prediction, reference in zip(predictions, references):
        for name, score in scorer.score(reference, prediction).items():
            totals[name] += score.fmeasure
    count = max(len(predictions), 1)
    return {name: total / count for name, total in totals.items()}


def bert_score_f1(predictions: list[str], references: list[str]) -> float:
    """Mean BERTScore F1 (0-1) with the default English model."""
    from bert_score import score

    _, _, f1 = score(predictions, references, lang="en", verbose=False)
    return float(f1.mean())


def all_scores(
    predictions: list[str], references: list[str], with_bertscore: bool = True
) -> dict[str, float]:
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same length")
    scores = {"bleu": bleu_score(predictions, references), **rouge_scores(predictions, references)}
    if with_bertscore:
        scores["bertscore_f1"] = bert_score_f1(predictions, references)
    return scores
