"""Unit tests for the TF-IDF + Linear SVM (LinearSVC) baseline pipeline."""

from pathlib import Path

import numpy as np
import pytest

from src.models.traditional.linear_svm import predict_svm_texts, train_linear_svm_pipeline
from src.models.traditional.logistic_regression import load_artifact, save_artifact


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
        "OnlyInValidationSvmToken great film!",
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
    svm_cfg = {"C": 1.0, "class_weight": None, "max_iter": 5000, "random_state": 42}
    return tfidf_cfg, svm_cfg


def test_svm_tfidf_fitted_only_on_train_and_decision_scores() -> None:
    X_train, y_train, X_val, y_val = _toy_data()
    tfidf_cfg, svm_cfg = _toy_configs()

    artifact, summary, y_pred, y_scores = train_linear_svm_pipeline(
        X_train, y_train, X_val, y_val, tfidf_cfg, svm_cfg
    )

    vocab = artifact["vectorizer"].vocabulary_
    assert "onlyinvalidationsvmtoken" not in vocab
    assert not hasattr(artifact["model"], "predict_proba")

    assert y_pred.shape == (len(X_val),)
    assert set(y_pred.tolist()).issubset({0, 1})
    assert y_scores.shape == (len(X_val),)
    assert np.all(np.isfinite(y_scores))

    m = summary["metrics"]
    assert m["roc_auc"] is not None
    assert 0.0 <= m["roc_auc"] <= 1.0
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "confusion_matrix", "classification_report"):
        assert key in m
    assert summary["n_features"] == len(vocab)


def test_svm_artifact_save_load_consistency(tmp_path: Path) -> None:
    X_train, y_train, X_val, y_val = _toy_data()
    tfidf_cfg, svm_cfg = _toy_configs()
    artifact, _, _, _ = train_linear_svm_pipeline(X_train, y_train, X_val, y_val, tfidf_cfg, svm_cfg)

    p1, s1 = predict_svm_texts(artifact, X_val)
    art_path = tmp_path / "svm_tfidf.joblib"
    save_artifact(artifact, art_path)
    loaded = load_artifact(art_path)
    p2, s2 = predict_svm_texts(loaded, X_val)

    np.testing.assert_array_equal(p1, p2)
    np.testing.assert_allclose(s1, s2)


def test_svm_invalid_and_empty_inputs() -> None:
    X_train, y_train, X_val, y_val = _toy_data()
    tfidf_cfg, svm_cfg = _toy_configs()
    artifact, _, _, _ = train_linear_svm_pipeline(X_train, y_train, X_val, y_val, tfidf_cfg, svm_cfg)

    with pytest.raises(ValueError, match="must not be empty"):
        predict_svm_texts(artifact, [])
    with pytest.raises(ValueError, match="non-empty string"):
        predict_svm_texts(artifact, ["  "])
    with pytest.raises(TypeError, match="sequence of strings"):
        predict_svm_texts(artifact, 999)  # type: ignore[arg-type]
