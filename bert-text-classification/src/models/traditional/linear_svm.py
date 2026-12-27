"""TF-IDF + Linear SVM (LinearSVC) baseline training, evaluation, and artifact I/O.

Uses ``decision_function()`` scores (not ``predict_proba()``) for ROC-AUC.
Reuses the shared TF-IDF builder, artifact I/O, and evaluation utilities from
Steps 4.1–4.3. Strictly uses Phase 4 train and validation splits only.
Never accesses official or supplemental test datasets.
"""

from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_curve
from sklearn.svm import LinearSVC

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config.settings import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_SEED,
    EXPERIMENTS_DIR,
    MODELS_DIR,
    PHASE4_TRAIN_PATH,
    PHASE4_VAL_PATH,
    POSITIVE_LABEL,
    REPORTS_DIR,
    load_experiment_config,
)
from src.evaluation.classification_metrics import evaluate_predictions
from src.models.traditional.logistic_regression import (
    build_tfidf_vectorizer,
    load_artifact,
    save_artifact,
)
from src.preprocessing.dataset_loader import load_cleaned_parquet

DEFAULT_SVM_ARTIFACT_PATH: Path = MODELS_DIR / "traditional" / "linear_svm_tfidf.joblib"
DEFAULT_SVM_METADATA_PATH: Path = EXPERIMENTS_DIR / "traditional" / "linear_svm_metadata.json"
DEFAULT_SVM_FIGURES_DIR: Path = REPORTS_DIR / "figures" / "phase4" / "step4_4"


def build_linear_svm(model_config: dict[str, Any]) -> LinearSVC:
    """Instantiate a configurable ``LinearSVC`` classifier."""
    return LinearSVC(
        C=float(model_config.get("C", 1.0)),
        class_weight=model_config.get("class_weight", None),
        max_iter=int(model_config.get("max_iter", 5000)),
        random_state=int(model_config.get("random_state", DEFAULT_SEED)),
    )


def train_linear_svm_pipeline(
    X_train: Sequence[str],
    y_train: Sequence[int],
    X_val: Sequence[str],
    y_val: Sequence[int],
    tfidf_config: dict[str, Any],
    model_config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray]:
    """Fit a fresh TF-IDF vectorizer and LinearSVC on training data only.

    Returns:
        ``(artifact, eval_summary, y_val_pred, y_val_scores)`` where
        ``y_val_scores`` are signed ``decision_function()`` margins.
    """
    if len(X_train) == 0 or len(X_val) == 0:
        raise ValueError("Training and validation text sequences must not be empty")
    if len(X_train) != len(y_train) or len(X_val) != len(y_val):
        raise ValueError("Text and label sequence lengths must match")

    vectorizer = build_tfidf_vectorizer(tfidf_config)
    model = build_linear_svm(model_config)

    t_train_start = time.perf_counter()
    X_train_vec = vectorizer.fit_transform(X_train)
    model.fit(X_train_vec, y_train)
    training_time_sec = time.perf_counter() - t_train_start

    t_inf_start = time.perf_counter()
    X_val_vec = vectorizer.transform(X_val)
    y_val_pred = model.predict(X_val_vec)
    y_val_scores = model.decision_function(X_val_vec)
    inference_time_sec = time.perf_counter() - t_inf_start
    avg_latency_ms = (inference_time_sec / len(X_val)) * 1000.0

    # evaluate_predictions uses decision_function() automatically for LinearSVC
    metrics = evaluate_predictions(model, X_val_vec, y_val, pos_label=POSITIVE_LABEL)

    artifact = {
        "model_name": "tfidf_linear_svm",
        "vectorizer": vectorizer,
        "model": model,
        "tfidf_config": dict(tfidf_config),
        "model_config": dict(model_config),
        "positive_label": POSITIVE_LABEL,
        "score_type": "decision_function",
    }

    eval_summary = {
        "metrics": metrics,
        "n_features": int(X_train_vec.shape[1]),
        "training_time_sec": round(float(training_time_sec), 4),
        "validation_inference_time_sec": round(float(inference_time_sec), 4),
        "avg_inference_latency_ms_per_review": round(float(avg_latency_ms), 4),
    }

    return artifact, eval_summary, np.asarray(y_val_pred), np.asarray(y_val_scores)


def predict_svm_texts(
    artifact: dict[str, Any],
    texts: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Predict binary sentiment labels and signed decision scores on new reviews."""
    if not isinstance(texts, (list, tuple, pd.Series, np.ndarray)):
        raise TypeError(f"texts must be a sequence of strings, got {type(texts).__name__}")
    text_list = list(texts)
    if len(text_list) == 0:
        raise ValueError("texts must not be empty")
    for i, t in enumerate(text_list):
        if not isinstance(t, str) or t.strip() == "":
            raise ValueError(f"texts[{i}] must be a non-empty string")

    vectorizer: TfidfVectorizer = artifact["vectorizer"]
    model: LinearSVC = artifact["model"]
    X_vec = vectorizer.transform(text_list)
    preds = np.asarray(model.predict(X_vec))
    scores = np.asarray(model.decision_function(X_vec))
    return preds, scores


def _save_visualizations(
    y_val: Sequence[int],
    y_val_scores: np.ndarray,
    metrics: dict[str, Any],
    artifact: dict[str, Any],
    figures_dir: Path,
    top_k: int = 15,
) -> list[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved: list[str] = []

    # 1. Confusion Matrix Heatmap
    cm = np.asarray(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt=",d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Predicted Neg (0)", "Predicted Pos (1)"],
        yticklabels=["Actual Neg (0)", "Actual Pos (1)"],
        annot_kws={"size": 12, "weight": "bold"},
        ax=ax,
    )
    ax.set_title("TF-IDF + Linear SVM — Confusion Matrix (Val)", fontsize=12.5, fontweight="bold", pad=12)
    plt.tight_layout()
    p_cm = figures_dir / "01_confusion_matrix.png"
    fig.savefig(p_cm, dpi=150)
    plt.close(fig)
    saved.append(str(p_cm))

    # 2. ROC Curve (from decision_function scores)
    fpr, tpr, _ = roc_curve(y_val, y_val_scores)
    auc_val = metrics["roc_auc"]
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    ax.plot(fpr, tpr, color="#DD8452", linewidth=2.2, label=f"Linear SVM (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], color="#888888", linestyle="--", linewidth=1.2, label="Random Baseline (AUC = 0.5000)")
    ax.set_title("TF-IDF + Linear SVM — ROC Curve (Decision Scores, Val)", fontsize=12.0, fontweight="bold", pad=12)
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.legend(loc="lower right", frameon=True)
    sns.despine(ax=ax, top=True, right=True)
    plt.tight_layout()
    p_roc = figures_dir / "02_roc_curve.png"
    fig.savefig(p_roc, dpi=150)
    plt.close(fig)
    saved.append(str(p_roc))

    # 3. Top Positive & Negative Signed Coefficients
    vectorizer: TfidfVectorizer = artifact["vectorizer"]
    model: LinearSVC = artifact["model"]
    feature_names = vectorizer.get_feature_names_out()
    coefs = model.coef_[0]
    top_neg_idx = np.argsort(coefs)[:top_k]
    top_pos_idx = np.argsort(coefs)[-top_k:]

    terms = np.concatenate([feature_names[top_neg_idx], feature_names[top_pos_idx]])
    weights = np.concatenate([coefs[top_neg_idx], coefs[top_pos_idx]])
    colors = ["#C44E52"] * top_k + ["#DD8452"] * top_k

    fig, ax = plt.subplots(figsize=(9, 8.2))
    ax.barh(range(len(terms)), weights, color=colors, edgecolor="none")
    ax.set_yticks(range(len(terms)))
    ax.set_yticklabels(terms, fontsize=9.5)
    ax.axvline(0.0, color="#333333", linewidth=0.9)
    ax.set_title(f"Top {top_k} Negative & Positive TF-IDF Features — Linear SVM", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("Signed Linear SVM Coefficient Weight", fontsize=11)
    sns.despine(ax=ax, top=True, right=True)
    plt.tight_layout()
    p_feat = figures_dir / "03_top_tfidf_features.png"
    fig.savefig(p_feat, dpi=150)
    plt.close(fig)
    saved.append(str(p_feat))

    return saved


def run_linear_svm_experiment(
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    train_path: Path | str = PHASE4_TRAIN_PATH,
    val_path: Path | str = PHASE4_VAL_PATH,
    artifact_path: Path | str = DEFAULT_SVM_ARTIFACT_PATH,
    metadata_path: Path | str = DEFAULT_SVM_METADATA_PATH,
    figures_dir: Path | str = DEFAULT_SVM_FIGURES_DIR,
) -> dict[str, Any]:
    """End-to-end Step 4.4 runner using Phase 4 train/validation splits only."""
    cfg = load_experiment_config(config_path)
    ml_cfg = cfg["traditional_ml"]
    tfidf_cfg = ml_cfg["tfidf"]
    svm_cfg = ml_cfg["linear_svm"]
    seed = int(svm_cfg.get("random_state", DEFAULT_SEED))

    X_train, y_train = load_cleaned_parquet(train_path, return_xy=True)
    X_val, y_val = load_cleaned_parquet(val_path, return_xy=True)

    artifact, eval_summary, _, y_val_scores = train_linear_svm_pipeline(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        tfidf_config=tfidf_cfg,
        model_config=svm_cfg,
    )

    saved_artifact = save_artifact(artifact, artifact_path)
    saved_figures = _save_visualizations(
        y_val=y_val,
        y_val_scores=y_val_scores,
        metrics=eval_summary["metrics"],
        artifact=artifact,
        figures_dir=Path(figures_dir),
    )

    metadata = {
        "model_name": "tfidf_linear_svm",
        "score_type": "decision_function",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tfidf_config": tfidf_cfg,
        "linear_svm_config": svm_cfg,
        "random_seed": seed,
        "train_size": int(len(X_train)),
        "validation_size": int(len(X_val)),
        "train_positive": int((y_train == 1).sum()),
        "train_negative": int((y_train == 0).sum()),
        "val_positive": int((y_val == 1).sum()),
        "val_negative": int((y_val == 0).sum()),
        "n_features": eval_summary["n_features"],
        "training_time_sec": eval_summary["training_time_sec"],
        "validation_inference_time_sec": eval_summary["validation_inference_time_sec"],
        "avg_inference_latency_ms_per_review": eval_summary["avg_inference_latency_ms_per_review"],
        "validation_metrics": eval_summary["metrics"],
        "artifact_path": str(saved_artifact),
        "figures": saved_figures,
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
    }

    meta_out = Path(metadata_path)
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    meta_out.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return metadata


if __name__ == "__main__":
    result = run_linear_svm_experiment()
    m = result["validation_metrics"]
    print("=== TF-IDF + LINEAR SVM (VALIDATION RESULTS) ===")
    print(f"Train size      : {result['train_size']:,} | Val size: {result['validation_size']:,}")
    print(f"TF-IDF features : {result['n_features']:,}")
    print(f"Accuracy        : {m['accuracy']:.4f}")
    print(f"Precision       : {m['precision']:.4f}")
    print(f"Recall          : {m['recall']:.4f}")
    print(f"F1-score        : {m['f1']:.4f}")
    print(f"ROC-AUC (margin): {m['roc_auc']:.4f}")
    print(f"Confusion Matrix: {m['confusion_matrix']}")
    print(f"Training time   : {result['training_time_sec']:.4f} s")
    print(f"Val inf time    : {result['validation_inference_time_sec']:.4f} s ({result['avg_inference_latency_ms_per_review']:.4f} ms/review)")
    print(f"Artifact saved  : {result['artifact_path']}")
    print(f"Metadata saved  : {DEFAULT_SVM_METADATA_PATH}")
    print(f"Figures saved   : {result['figures']}")
