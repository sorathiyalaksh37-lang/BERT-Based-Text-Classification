"""Unit tests for binary classification evaluation metrics."""

import numpy as np
import pytest

from src.evaluation.classification_metrics import (
    compute_binary_metrics,
    evaluate_predictions,
)


def test_compute_binary_metrics_with_probabilities() -> None:
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]
    y_score = [0.1, 0.6, 0.8, 0.9]

    metrics = compute_binary_metrics(y_true, y_pred, y_score=y_score)
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(0.8)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]
    assert "positive" in metrics["classification_report"]
    assert "negative" in metrics["classification_report"]


def test_compute_binary_metrics_without_scores() -> None:
    metrics = compute_binary_metrics([0, 1, 0, 1], [0, 1, 0, 1])
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["roc_auc"] is None


def test_evaluate_predictions_with_predict_proba() -> None:
    class DummyProbaModel:
        classes_ = np.array([0, 1])

        def predict(self, X):
            return np.array([0, 1, 0, 1])

        def predict_proba(self, X):
            return np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.1, 0.9]])

    metrics = evaluate_predictions(DummyProbaModel(), [0, 1, 2, 3], [0, 1, 0, 1])
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(1.0)


def test_evaluate_predictions_with_decision_function() -> None:
    class DummySvmModel:
        def predict(self, X):
            return np.array([0, 1, 0, 1])

        def decision_function(self, X):
            return np.array([-2.0, 1.5, -0.5, 2.2])

    metrics = evaluate_predictions(DummySvmModel(), [0, 1, 2, 3], [0, 1, 0, 1])
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(1.0)


def test_invalid_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError, match="same length"):
        compute_binary_metrics([0, 1], [0])
    with pytest.raises(ValueError, match="invalid binary label"):
        compute_binary_metrics([0, 2], [0, 1])
    with pytest.raises(ValueError, match="must not be empty"):
        compute_binary_metrics([], [])
    with pytest.raises(ValueError, match="NaN or infinite"):
        compute_binary_metrics([0, 1], [0, 1], y_score=[0.1, float("nan")])
