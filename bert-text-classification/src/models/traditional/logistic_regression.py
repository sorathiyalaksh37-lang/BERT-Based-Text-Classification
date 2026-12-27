"""TF-IDF + Logistic Regression baseline training, evaluation, and artifact I/O.

Strictly uses the Phase 4 train and validation splits only. Never accesses
official or supplemental test datasets during training or validation.
"""

from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config.settings import (
    DEFAULT_CONFIG_PATH,
    EXPERIMENTS_DIR,
    MODELS_DIR,
    PHASE4_TRAIN_PATH,
    PHASE4_VAL_PATH,
    POSITIVE_LABEL,
    REPORTS_DIR,
    load_experiment_config,
)
from src.evaluation.classification_metrics import evaluate_predictions
from src.preprocessing.dataset_loader import load_cleaned_parquet

DEFAULT_ARTIFACT_PATH: Path = MODELS_DIR / "traditional" / "logistic_regression_tfidf.joblib"
DEFAULT_METADATA_PATH: Path = EXPERIMENTS_DIR / "traditional" / "logistic_regression_metadata.json"
DEFAULT_FIGURES_DIR: Path = REPORTS_DIR / "figures" / "phase4" / "step4_2"


def build_tfidf_vectorizer(tfidf_config: dict[str, Any]) -> TfidfVectorizer:
    """Instantiate a configurable ``TfidfVectorizer`` from config settings."""
    ngram_range = tuple(tfidf_config.get("ngram_range", (1, 2)))
    if len(ngram_range) != 2:
        raise ValueError(f"ngram_range must have length 2, got {ngram_range!r}")

    return TfidfVectorizer(
        ngram_range=(int(ngram_range[0]), int(ngram_range[1])),
        max_features=int(tfidf_config.get("max_features", 20_000)),
        min_df=tfidf_config.get("min_df", 2),
        max_df=tfidf_config.get("max_df", 0.95),
        sublinear_tf=bool(tfidf_config.get("sublinear_tf", True)),
        lowercase=bool(tfidf_config.get("lowercase", True)),
    )


def build_logistic_regression(model_config: dict[str, Any]) -> LogisticRegression:
    """Instantiate a configurable ``LogisticRegression`` classifier."""
    return LogisticRegression(
        max_iter=int(model_config.get("max_iter", 1000)),
        random_state=int(model_config.get("random_state", 42)),
        solver=str(model_config.get("solver", "liblinear")),
        class_weight=model_config.get("class_weight", None),
    )


def train_logistic_regression_pipeline(
    X_train: Sequence[str],
    y_train: Sequence[int],
    X_val: Sequence[str],
    y_val: Sequence[int],
    tfidf_config: dict[str, Any],
    model_config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray]:
    """Fit TF-IDF and Logistic Regression on training data only and evaluate on validation.

    Returns:
        ``(artifact, eval_summary, y_val_pred, y_val_proba)``
    """
    if len(X_train) == 0 or len(X_val) == 0:
        raise ValueError("Training and validation text sequences must not be empty")
    if len(X_train) != len(y_train) or len(X_val) != len(y_val):
        raise ValueError("Text and label sequence lengths must match")

    vectorizer = build_tfidf_vectorizer(tfidf_config)
    model = build_logistic_regression(model_config)

    # Fit vectorizer and model STRICTLY on training data
    t_train_start = time.perf_counter()
    X_train_vec = vectorizer.fit_transform(X_train)
    model.fit(X_train_vec, y_train)
    training_time_sec = time.perf_counter() - t_train_start

    # Transform validation text and run timed inference
    t_inf_start = time.perf_counter()
    X_val_vec = vectorizer.transform(X_val)
    y_val_pred = model.predict(X_val_vec)
    classes = list(model.classes_)
    pos_idx = classes.index(POSITIVE_LABEL)
    y_val_proba = model.predict_proba(X_val_vec)[:, pos_idx]
    inference_time_sec = time.perf_counter() - t_inf_start
    avg_latency_ms = (inference_time_sec / len(X_val)) * 1000.0

    # Compute metrics using shared evaluation utility
    metrics = evaluate_predictions(model, X_val_vec, y_val, pos_label=POSITIVE_LABEL)

    artifact = {
        "model_name": "tfidf_logistic_regression",
        "vectorizer": vectorizer,
        "model": model,
        "tfidf_config": dict(tfidf_config),
        "model_config": dict(model_config),
        "positive_label": POSITIVE_LABEL,
    }

    eval_summary = {
        "metrics": metrics,
        "n_features": int(X_train_vec.shape[1]),
        "training_time_sec": round(float(training_time_sec), 4),
        "validation_inference_time_sec": round(float(inference_time_sec), 4),
        "avg_inference_latency_ms_per_review": round(float(avg_latency_ms), 4),
    }

    return artifact, eval_summary, np.asarray(y_val_pred), np.asarray(y_val_proba)


def save_artifact(artifact: dict[str, Any], path: Path | str = DEFAULT_ARTIFACT_PATH) -> Path:
    """Persist the trained model + fitted vectorizer bundle via ``joblib``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, out_path)
    return out_path


def load_artifact(path: Path | str = DEFAULT_ARTIFACT_PATH) -> dict[str, Any]:
    """Load a persisted model + vectorizer bundle."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {file_path}")
    artifact = joblib.load(file_path)
    for key in ("vectorizer", "model"):
        if key not in artifact:
            raise ValueError(f"Invalid artifact at {file_path}: missing key {key!r}")
    return artifact


def predict_texts(
    artifact: dict[str, Any],
    texts: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Predict binary sentiment labels and positive-class probabilities on new reviews."""
    if not isinstance(texts, (list, tuple, pd.Series, np.ndarray)):
        raise TypeError(f"texts must be a sequence of strings, got {type(texts).__name__}")
    text_list = list(texts)
    if len(text_list) == 0:
        raise ValueError("texts must not be empty")
    for i, t in enumerate(text_list):
        if not isinstance(t, str) or t.strip() == "":
            raise ValueError(f"texts[{i}] must be a non-empty string")

    vectorizer: TfidfVectorizer = artifact["vectorizer"]
    model: LogisticRegression = artifact["model"]
    pos_label = int(artifact.get("positive_label", POSITIVE_LABEL))

    X_vec = vectorizer.transform(text_list)
    preds = np.asarray(model.predict(X_vec))
    classes = list(model.classes_)
    pos_idx = classes.index(pos_label)
    probs = np.asarray(model.predict_proba(X_vec)[:, pos_idx])
    return preds, probs


def _save_visualizations(
    y_val: Sequence[int],
    y_val_proba: np.ndarray,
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
    ax.set_title("TF-IDF + Logistic Regression — Confusion Matrix (Val)", fontsize=12.5, fontweight="bold", pad=12)
    plt.tight_layout()
    p_cm = figures_dir / "01_confusion_matrix.png"
    fig.savefig(p_cm, dpi=150)
    plt.close(fig)
    saved.append(str(p_cm))

    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(y_val, y_val_proba)
    auc_val = metrics["roc_auc"]
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    ax.plot(fpr, tpr, color="#4C72B0", linewidth=2.2, label=f"Logistic Regression (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], color="#888888", linestyle="--", linewidth=1.2, label="Random Baseline (AUC = 0.5000)")
    ax.set_title("TF-IDF + Logistic Regression — ROC Curve (Validation)", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.legend(loc="lower right", frameon=True)
    sns.despine(ax=ax, top=True, right=True)
    plt.tight_layout()
    p_roc = figures_dir / "02_roc_curve.png"
    fig.savefig(p_roc, dpi=150)
    plt.close(fig)
    saved.append(str(p_roc))

    # 3. Top Positive & Negative TF-IDF Feature Weights
    vectorizer: TfidfVectorizer = artifact["vectorizer"]
    model: LogisticRegression = artifact["model"]
    feature_names = vectorizer.get_feature_names_out()
    coefs = model.coef_[0]
    top_neg_idx = np.argsort(coefs)[:top_k]
    top_pos_idx = np.argsort(coefs)[-top_k:]

    terms = np.concatenate([feature_names[top_neg_idx], feature_names[top_pos_idx]])
    weights = np.concatenate([coefs[top_neg_idx], coefs[top_pos_idx]])
    colors = ["#C44E52"] * top_k + ["#4C72B0"] * top_k

    fig, ax = plt.subplots(figsize=(9, 8.2))
    ax.barh(range(len(terms)), weights, color=colors, edgecolor="none")
    ax.set_yticks(range(len(terms)))
    ax.set_yticklabels(terms, fontsize=9.5)
    ax.axvline(0.0, color="#333333", linewidth=0.9)
    ax.set_title(f"Top {top_k} Negative & Positive TF-IDF Features — Logistic Regression", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("Model Coefficient Weight", fontsize=11)
    sns.despine(ax=ax, top=True, right=True)
    plt.tight_layout()
    p_feat = figures_dir / "03_top_tfidf_features.png"
    fig.savefig(p_feat, dpi=150)
    plt.close(fig)
    saved.append(str(p_feat))

    return saved


def run_logistic_regression_experiment(
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    train_path: Path | str = PHASE4_TRAIN_PATH,
    val_path: Path | str = PHASE4_VAL_PATH,
    artifact_path: Path | str = DEFAULT_ARTIFACT_PATH,
    metadata_path: Path | str = DEFAULT_METADATA_PATH,
    figures_dir: Path | str = DEFAULT_FIGURES_DIR,
) -> dict[str, Any]:
    """End-to-end Step 4.2 runner using Phase 4 train/validation splits only."""
    cfg = load_experiment_config(config_path)
    ml_cfg = cfg["traditional_ml"]
    tfidf_cfg = ml_cfg["tfidf"]
    lr_cfg = ml_cfg["logistic_regression"]

    X_train, y_train = load_cleaned_parquet(train_path, return_xy=True)
    X_val, y_val = load_cleaned_parquet(val_path, return_xy=True)

    artifact, eval_summary, _, y_val_proba = train_logistic_regression_pipeline(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        tfidf_config=tfidf_cfg,
        model_config=lr_cfg,
    )

    saved_artifact = save_artifact(artifact, artifact_path)
    saved_figures = _save_visualizations(
        y_val=y_val,
        y_val_proba=y_val_proba,
        metrics=eval_summary["metrics"],
        artifact=artifact,
        figures_dir=Path(figures_dir),
    )

    metadata = {
        "model_name": "tfidf_logistic_regression",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tfidf_config": tfidf_cfg,
        "logistic_regression_config": lr_cfg,
        "random_seed": int(lr_cfg.get("random_state", 42)),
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
    result = run_logistic_regression_experiment()
    m = result["validation_metrics"]
    print("=== TF-IDF + LOGISTIC REGRESSION (VALIDATION RESULTS) ===")
    print(f"Train size      : {result['train_size']:,} | Val size: {result['validation_size']:,}")
    print(f"TF-IDF features : {result['n_features']:,}")
    print(f"Accuracy        : {m['accuracy']:.4f}")
    print(f"Precision       : {m['precision']:.4f}")
    print(f"Recall          : {m['recall']:.4f}")
    print(f"F1-score        : {m['f1']:.4f}")
    print(f"ROC-AUC         : {m['roc_auc']:.4f}")
    print(f"Confusion Matrix: {m['confusion_matrix']}")
    print(f"Training time   : {result['training_time_sec']:.4f} s")
    print(f"Val inf time    : {result['validation_inference_time_sec']:.4f} s ({result['avg_inference_latency_ms_per_review']:.4f} ms/review)")
    print(f"Artifact saved  : {result['artifact_path']}")
    print(f"Metadata saved  : {DEFAULT_METADATA_PATH}")
    print(f"Figures saved   : {result['figures']}")
