"""Unified prediction interface for persisted traditional ML sentiment artifacts.

Supports:
    - ``logistic_regression`` (TF-IDF + Logistic Regression; probability output)
    - ``naive_bayes`` (TF-IDF + Multinomial Naive Bayes; probability output)
    - ``linear_svm`` (TF-IDF + Linear SVM; signed decision_function margin)

Does not retrain models, refit vectorizers, or access test datasets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence, Union

import numpy as np

from src.config.settings import MODELS_DIR, POSITIVE_LABEL
from src.models.traditional.logistic_regression import load_artifact

SUPPORTED_MODELS: dict[str, dict[str, Any]] = {
    "logistic_regression": {
        "path": MODELS_DIR / "traditional" / "logistic_regression_tfidf.joblib",
        "score_type": "probability",
    },
    "naive_bayes": {
        "path": MODELS_DIR / "traditional" / "naive_bayes_tfidf.joblib",
        "score_type": "probability",
    },
    "linear_svm": {
        "path": MODELS_DIR / "traditional" / "linear_svm_tfidf.joblib",
        "score_type": "decision_function",
    },
}

LABEL_TO_TEXT: dict[int, str] = {0: "negative", 1: "positive"}


def list_supported_models() -> list[str]:
    """Return the supported traditional ML model identifiers."""
    return list(SUPPORTED_MODELS.keys())


def predict_sentiment(
    model_name: str,
    texts: Union[str, Sequence[str]],
    artifact_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Predict sentiment using a saved traditional ML artifact.

    Args:
        model_name: One of ``'logistic_regression'``, ``'naive_bayes'``, or ``'linear_svm'``.
        texts: A single review string or a non-empty sequence of review strings.
        artifact_path: Optional override path to the saved ``.joblib`` artifact.

    Returns:
        List of prediction dicts, one per input review, with explicit keys:
        ``model``, ``label``, ``sentiment``, ``score_type``, and ``score``
        (positive-class probability in ``[0, 1]`` for LR/NB, or signed margin
        from ``decision_function()`` for Linear SVM).
    """
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model_name {model_name!r}. Choose one of: {list_supported_models()}"
        )

    if isinstance(texts, str):
        text_list = [texts]
    elif isinstance(texts, Sequence) and not isinstance(texts, (bytes, bytearray)):
        text_list = list(texts)
    else:
        raise TypeError(f"texts must be a string or sequence of strings, got {type(texts).__name__}")

    if len(text_list) == 0:
        raise ValueError("texts must not be empty")

    for i, item in enumerate(text_list):
        if not isinstance(item, str) or item.strip() == "":
            raise ValueError(f"texts[{i}] must be a non-empty string")

    spec = SUPPORTED_MODELS[model_name]
    path = Path(artifact_path) if artifact_path is not None else spec["path"]
    score_type: str = spec["score_type"]

    artifact = load_artifact(path)
    vectorizer = artifact["vectorizer"]
    model = artifact["model"]
    pos_label = int(artifact.get("positive_label", POSITIVE_LABEL))

    X_vec = vectorizer.transform(text_list)
    preds = np.asarray(model.predict(X_vec), dtype=int)

    if score_type == "probability":
        pos_idx = list(model.classes_).index(pos_label)
        scores = np.asarray(model.predict_proba(X_vec)[:, pos_idx], dtype=float)
    else:
        scores = np.asarray(model.decision_function(X_vec), dtype=float)

    results: list[dict[str, Any]] = []
    for pred, score in zip(preds.tolist(), scores.tolist()):
        results.append(
            {
                "model": model_name,
                "label": pred,
                "sentiment": LABEL_TO_TEXT[pred],
                "score_type": score_type,
                "score": float(score),
            }
        )
    return results
