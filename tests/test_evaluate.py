import numpy as np
import pytest

from src.evaluate import evaluate


class StubModel:
    """Treats X as the positive-class probabilities, so results are known."""

    def predict_proba(self, X):
        p = np.asarray(X, dtype=float)
        return np.column_stack([1 - p, p])


def test_perfect_classifier_scores_one_on_every_metric():
    result = evaluate(StubModel(), [0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])

    assert result == pytest.approx({
        "accuracy": 1.0, "precision": 1.0, "recall": 1.0,
        "f1": 1.0, "roc_auc": 1.0, "average_precision": 1.0,
    })


def test_imperfect_classifier_scores_match_hand_calculation():
    # Predictions are [0, 1, 0, 1]: one each of TN, FP, FN, TP.
    result = evaluate(StubModel(), [0.1, 0.6, 0.4, 0.9], [0, 0, 1, 1])

    assert result == pytest.approx({
        "accuracy": 0.5, "precision": 0.5, "recall": 0.5,
        "f1": 0.5, "roc_auc": 0.75, "average_precision": 5 / 6,
    })


def test_probability_equal_to_threshold_is_positive():
    result = evaluate(StubModel(), [0.2, 0.7], [0, 1], threshold=0.7)

    assert result["recall"] == 1.0
    assert result["precision"] == 1.0


def test_no_positive_predictions_gives_zero_precision_and_f1():
    result = evaluate(StubModel(), [0.1, 0.2, 0.3, 0.4], [0, 0, 1, 1],
                      threshold=0.99)

    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["f1"] == 0.0
    assert result["accuracy"] == 0.5
    # Ranking metrics ignore the threshold.
    assert result["roc_auc"] == 1.0


def test_mismatched_lengths_raise_value_error():
    with pytest.raises(ValueError, match="inconsistent numbers of samples"):
        evaluate(StubModel(), [0.1, 0.9, 0.8], [0, 1])