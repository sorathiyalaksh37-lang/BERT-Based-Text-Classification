"""Unit tests for the TF-IDF + Logistic Regression baseline pipeline."""

from pathlib import Path

import numpy as np
import pytest

from src.models.traditional.logistic_regression import (
    load_artifact,
    predict_texts,
    save_artifact,
    train_logistic_regression_pipeline,
)


def _toy_data():
    X_train = [
        "This movie was amazing and wonderful, I loved every scene!",
        "Brilliant acting, great story, highly recommended film.",
        "Fantastic direction and superb cinematography, truly inspiring.",
        "An awesome masterpiece with unforgettable performances.",
        "Terrible boring movie, complete waste of time.",
        "Awful acting, horrible script, I hated this film.",
        "Worst movie ever made, painfully dull and disappointing.",
        "Poor plot and bad dialogue, would never recommend.",
    ]
    y_train = [1, 1, 1, 1, 0, 0, 0, 0]
    X_val = [
        "Wonderful acting and amazing story, loved it!",
        "Horrible waste of time, boring and awful.",
        "UniqueOnlyInValToken great film!",
    ]
    y_val = [1, 0, 1]
    return X_train, y_train, X_val, y_val


def _toy_configs():
    tfidf_cfg = {
        "ngram_range": [1, 2],
        "max_features": 500,
        "min_df": 1,
        "max_df": 0.95,
        "sublinear_tf": True,
        "lowercase": True,
    }
    lr_cfg = {
        "max_iter": 1000,
        "random_state": 42,
        "solver": "liblinear",
        "class_weight": None,
    }
    return tfidf_cfg, lr_cfg


def test_tfidf_fitted_only_on_train_and_pipeline_trains() -> None:
    X_train, y_train, X_val, y_val = _toy_data()
    tfidf_cfg, lr_cfg = _toy_configs()

    artifact, summary, y_pred, y_proba = train_logistic_regression_pipeline(
        X_train, y_train, X_val, y_val, tfidf_cfg, lr_cfg
    )

    # Validation-only token must NOT be present in fitted vocabulary
    vocab = artifact["vectorizer"].vocabulary_
    assert "uniqueonlyinvaltoken" not in vocab

    # Prediction shapes, labels, and valid probabilities
    assert y_pred.shape == (len(X_val),)
    assert set(y_pred.tolist()).issubset({0, 1})
    assert y_proba.shape == (len(X_val),)
    assert np.all((y_proba >= 0.0) & (y_proba <= 1.0))

    # Metrics computed cleanly
    m = summary["metrics"]
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "confusion_matrix", "classification_report"):
        assert key in m
    assert summary["n_features"] == len(vocab)


def test_artifact_save_load_and_prediction_consistency(tmp_path: Path) -> None:
    X_train, y_train, X_val, y_val = _toy_data()
    tfidf_cfg, lr_cfg = _toy_configs()
    artifact, _, _, _ = train_logistic_regression_pipeline(
        X_train, y_train, X_val, y_val, tfidf_cfg, lr_cfg
    )

    p1, prob1 = predict_texts(artifact, X_val)
    art_path = tmp_path / "lr_tfidf.joblib"
    save_artifact(artifact, art_path)
    loaded = load_artifact(art_path)
    p2, prob2 = predict_texts(loaded, X_val)

    np.testing.assert_array_equal(p1, p2)
    np.testing.assert_allclose(prob1, prob2)


def test_predict_texts_invalid_and_empty_inputs() -> None:
    X_train, y_train, X_val, y_val = _toy_data()
    tfidf_cfg, lr_cfg = _toy_configs()
    artifact, _, _, _ = train_logistic_regression_pipeline(
        X_train, y_train, X_val, y_val, tfidf_cfg, lr_cfg
    )

    with pytest.raises(ValueError, match="must not be empty"):
        predict_texts(artifact, [])
    with pytest.raises(ValueError, match="non-empty string"):
        predict_texts(artifact, ["   "])
    with pytest.raises(TypeError, match="sequence of strings"):
        predict_texts(artifact, 123)  # type: ignore[arg-type]


def test_load_missing_artifact_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Model artifact not found"):
        load_artifact(tmp_path / "missing.joblib")
