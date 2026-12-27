"""Reusable binary classification metrics for traditional ML and BERT models.

Convention:
    - Binary sentiment labels are strictly ``{0, 1}``.
    - Positive class label is ``1`` (``POSITIVE_LABEL``).
    - Negative class label is ``0`` (``NEGATIVE_LABEL``).
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config.settings import NEGATIVE_LABEL, POSITIVE_LABEL

VALID_BINARY_LABELS: set[int] = {NEGATIVE_LABEL, POSITIVE_LABEL}


def _to_1d_array(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    return arr


def _validate_binary_labels(y: np.ndarray, name: str) -> None:
    if pd.isna(y).any():
        raise ValueError(f"{name} must not contain NaN or None values")
    unique = set(y.tolist())
    if not unique.issubset(VALID_BINARY_LABELS):
        invalid = sorted(unique - VALID_BINARY_LABELS)
        raise ValueError(f"{name} contains invalid binary label(s): {invalid}. Expected subset of [0, 1].")


def compute_binary_metrics(
    y_true: Any,
    y_pred: Any,
    y_score: Optional[Any] = None,
    pos_label: int = POSITIVE_LABEL,
) -> dict[str, Any]:
    """Compute binary classification metrics from ground-truth and predicted labels.

    Args:
        y_true: Ground-truth binary labels (``{0, 1}``).
        y_pred: Predicted binary labels (``{0, 1}``).
        y_score: Optional continuous scores for ROC-AUC — either predicted
            probabilities for the positive class or raw decision-function
            scores (e.g., from ``LinearSVC.decision_function``).
        pos_label: Positive class label (defaults to ``1``).

    Returns:
        Dictionary containing ``accuracy``, ``precision``, ``recall``, ``f1``,
        ``roc_auc`` (``float`` or ``None`` if ``y_score`` is omitted),
        ``confusion_matrix`` (2x2 nested list for labels ``[0, 1]``), and
        ``classification_report`` (dict from scikit-learn).
    """
    yt = _to_1d_array(y_true, "y_true")
    yp = _to_1d_array(y_pred, "y_pred")
    if yt.shape != yp.shape:
        raise ValueError(f"y_true and y_pred must have the same length, got {yt.shape[0]} and {yp.shape[0]}")

    _validate_binary_labels(yt, "y_true")
    _validate_binary_labels(yp, "y_pred")

    roc_auc: Optional[float] = None
    if y_score is not None:
        ys = _to_1d_array(y_score, "y_score").astype(float)
        if ys.shape != yt.shape:
            raise ValueError(f"y_score must match y_true length, got {ys.shape[0]} and {yt.shape[0]}")
        if np.isnan(ys).any() or np.isinf(ys).any():
            raise ValueError("y_score must not contain NaN or infinite values")
        if len(np.unique(yt)) < 2:
            raise ValueError("ROC-AUC requires both classes {0, 1} to be present in y_true")
        roc_auc = float(roc_auc_score(yt, ys))

    cm = confusion_matrix(yt, yp, labels=[NEGATIVE_LABEL, POSITIVE_LABEL])
    report = classification_report(
        yt,
        yp,
        labels=[NEGATIVE_LABEL, POSITIVE_LABEL],
        target_names=["negative", "positive"],
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": float(accuracy_score(yt, yp)),
        "precision": float(precision_score(yt, yp, pos_label=pos_label, zero_division=0)),
        "recall": float(recall_score(yt, yp, pos_label=pos_label, zero_division=0)),
        "f1": float(f1_score(yt, yp, pos_label=pos_label, zero_division=0)),
        "roc_auc": roc_auc,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def evaluate_predictions(
    model: Any,
    X: Any,
    y_true: Any,
    pos_label: int = POSITIVE_LABEL,
) -> dict[str, Any]:
    """Evaluate a fitted classifier using ``predict_proba`` or ``decision_function`` for ROC-AUC.

    Handles models without ``predict_proba`` (such as ``LinearSVC``) seamlessly
    by falling back to ``decision_function``.
    """
    y_pred = model.predict(X)
    y_score: Optional[np.ndarray] = None

    if hasattr(model, "predict_proba"):
        probs = np.asarray(model.predict_proba(X))
        if probs.ndim == 2 and probs.shape[1] >= 2:
            classes = list(getattr(model, "classes_", [NEGATIVE_LABEL, POSITIVE_LABEL]))
            pos_idx = classes.index(pos_label)
            y_score = probs[:, pos_idx]
    elif hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(X))
        if scores.ndim == 1:
            y_score = scores

    return compute_binary_metrics(y_true, y_pred, y_score=y_score, pos_label=pos_label)
