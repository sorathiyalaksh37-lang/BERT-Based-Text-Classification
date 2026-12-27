"""Unit tests for the unified traditional ML prediction interface."""

import math

import pytest

from src.models.traditional.predictor import list_supported_models, predict_sentiment


SAMPLE_REVIEWS = [
    "An extraordinary film with brilliant acting and a deeply moving story. Loved every minute!",
    "Terrible, boring waste of time. Awful script and dreadful performances throughout.",
    "Not good at all, I wouldn't recommend this disappointing movie to anyone.",
]


def test_list_supported_models() -> None:
    assert list_supported_models() == ["logistic_regression", "naive_bayes", "linear_svm"]


@pytest.mark.parametrize("model_name", ["logistic_regression", "naive_bayes", "linear_svm"])
def test_predict_sentiment_batch_all_saved_artifacts(model_name: str) -> None:
    results = predict_sentiment(model_name, SAMPLE_REVIEWS)
    assert len(results) == len(SAMPLE_REVIEWS)

    for r in results:
        assert r["model"] == model_name
        assert r["label"] in (0, 1)
        assert r["sentiment"] in ("negative", "positive")
        assert math.isfinite(r["score"])
        if model_name in ("logistic_regression", "naive_bayes"):
            assert r["score_type"] == "probability"
            assert 0.0 <= r["score"] <= 1.0
        else:
            assert r["score_type"] == "decision_function"


def test_predict_sentiment_single_string() -> None:
    res = predict_sentiment("logistic_regression", SAMPLE_REVIEWS[0])
    assert len(res) == 1
    assert res[0]["label"] == 1
    assert res[0]["sentiment"] == "positive"


def test_predict_sentiment_validation_errors() -> None:
    with pytest.raises(ValueError, match="Unsupported model_name"):
        predict_sentiment("unknown_model", "Great movie!")
    with pytest.raises(ValueError, match="must not be empty"):
        predict_sentiment("logistic_regression", [])
    with pytest.raises(ValueError, match="non-empty string"):
        predict_sentiment("naive_bayes", "   ")
    with pytest.raises(TypeError, match="string or sequence"):
        predict_sentiment("linear_svm", 123)  # type: ignore[arg-type]
