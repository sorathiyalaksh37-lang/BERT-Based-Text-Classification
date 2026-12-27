"""Unit tests for TF-IDF + Multinomial Naive Bayes and lazy package imports."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.models.traditional.logistic_regression import load_artifact, predict_texts, save_artifact
from src.models.traditional.naive_bayes import train_naive_bayes_pipeline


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
        "OnlyInValidationToken great film!",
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
    nb_cfg = {"alpha": 1.0, "fit_prior": True, "force_alpha": True}
    return tfidf_cfg, nb_cfg


def test_nb_tfidf_fitted_only_on_train_and_metrics() -> None:
    X_train, y_train, X_val, y_val = _toy_data()
    tfidf_cfg, nb_cfg = _toy_configs()

    artifact, summary, y_pred, y_proba = train_naive_bayes_pipeline(
        X_train, y_train, X_val, y_val, tfidf_cfg, nb_cfg
    )

    vocab = artifact["vectorizer"].vocabulary_
    assert "onlyinvalidationtoken" not in vocab
    assert y_pred.shape == (len(X_val),)
    assert set(y_pred.tolist()).issubset({0, 1})
    assert y_proba.shape == (len(X_val),)
    assert np.all((y_proba >= 0.0) & (y_proba <= 1.0))

    m = summary["metrics"]
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "confusion_matrix", "classification_report"):
        assert key in m
    assert summary["n_features"] == len(vocab)


def test_nb_artifact_save_load_consistency(tmp_path: Path) -> None:
    X_train, y_train, X_val, y_val = _toy_data()
    tfidf_cfg, nb_cfg = _toy_configs()
    artifact, _, _, _ = train_naive_bayes_pipeline(X_train, y_train, X_val, y_val, tfidf_cfg, nb_cfg)

    p1, prob1 = predict_texts(artifact, X_val)
    art_path = tmp_path / "nb_tfidf.joblib"
    save_artifact(artifact, art_path)
    loaded = load_artifact(art_path)
    p2, prob2 = predict_texts(loaded, X_val)

    np.testing.assert_array_equal(p1, p2)
    np.testing.assert_allclose(prob1, prob2)


def test_nb_invalid_and_empty_inputs() -> None:
    X_train, y_train, X_val, y_val = _toy_data()
    tfidf_cfg, nb_cfg = _toy_configs()
    artifact, _, _, _ = train_naive_bayes_pipeline(X_train, y_train, X_val, y_val, tfidf_cfg, nb_cfg)

    with pytest.raises(ValueError, match="must not be empty"):
        predict_texts(artifact, [])
    with pytest.raises(ValueError, match="non-empty string"):
        predict_texts(artifact, ["   "])
    with pytest.raises(TypeError, match="sequence of strings"):
        predict_texts(artifact, 42)  # type: ignore[arg-type]


def test_lazy_init_no_runpy_runtime_warning() -> None:
    # Regression test: importing submodule via runpy must not emit RuntimeWarning
    proc = subprocess.run(
        [sys.executable, "-W", "error::RuntimeWarning", "-m", "runpy_check_placeholder"],
        capture_output=True,
        text=True,
    )
    # Run an inline check that simulates `python -m` import order without training
    check = subprocess.run(
        [
            sys.executable,
            "-W",
            "error::RuntimeWarning",
            "-c",
            "import runpy; runpy._get_module_details('src.models.traditional.naive_bayes'); "
            "runpy._get_module_details('src.models.traditional.logistic_regression')",
        ],
        capture_output=True,
        text=True,
    )
    assert check.returncode == 0, check.stderr
    assert proc.returncode != 0  # sanity check placeholder module doesn't exist
