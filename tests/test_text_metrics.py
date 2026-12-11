import pytest

pytest.importorskip("sacrebleu")
pytest.importorskip("rouge_score")

from src.evaluation.text_metrics import all_scores, bleu_score, rouge_scores

TEXT = ["I am sorry to hear that, I can help you with your refund request."]


def test_identical_text_scores_high():
    assert bleu_score(TEXT, TEXT) == pytest.approx(100.0)
    assert rouge_scores(TEXT, TEXT)["rougeL"] == pytest.approx(1.0)


def test_unrelated_text_scores_low():
    scores = all_scores(["Completely different words appear here."], TEXT, with_bertscore=False)
    assert scores["bleu"] < 10
    assert scores["rouge2"] < 0.1
    assert "bertscore_f1" not in scores


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        all_scores(["a"], ["a", "b"], with_bertscore=False)
