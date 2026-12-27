"""Unified validation comparison, error analysis, and McNemar's test utilities.

Strictly loads pre-trained traditional ML artifacts and evaluates them on the
Phase 4 validation split only. Never retrains models, never refits vectorizers,
and never accesses official or supplemental test datasets.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import binomtest, chi2
from sklearn.metrics import roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config.settings import (
    EXPERIMENTS_DIR,
    MODELS_DIR,
    PHASE4_VAL_PATH,
    POSITIVE_LABEL,
    REPORTS_DIR,
)
from src.evaluation.classification_metrics import compute_binary_metrics
from src.models.traditional.logistic_regression import load_artifact
from src.preprocessing.dataset_loader import load_cleaned_parquet

DEFAULT_OUTPUT_DIR: Path = EXPERIMENTS_DIR / "traditional"
DEFAULT_COMPARISON_CSV: Path = DEFAULT_OUTPUT_DIR / "traditional_ml_comparison.csv"
DEFAULT_COMPARISON_JSON: Path = DEFAULT_OUTPUT_DIR / "traditional_ml_comparison.json"
DEFAULT_ERROR_PARQUET: Path = DEFAULT_OUTPUT_DIR / "validation_error_analysis.parquet"
DEFAULT_FIGURES_DIR: Path = REPORTS_DIR / "figures" / "phase4" / "step4_5"

MODEL_SPECS: list[dict[str, Any]] = [
    {
        "key": "lr",
        "display_name": "Logistic Regression",
        "artifact_path": MODELS_DIR / "traditional" / "logistic_regression_tfidf.joblib",
        "metadata_path": EXPERIMENTS_DIR / "traditional" / "logistic_regression_metadata.json",
        "score_type": "probability",
        "color": "#4C72B0",
    },
    {
        "key": "nb",
        "display_name": "Multinomial Naive Bayes",
        "artifact_path": MODELS_DIR / "traditional" / "naive_bayes_tfidf.joblib",
        "metadata_path": EXPERIMENTS_DIR / "traditional" / "naive_bayes_metadata.json",
        "score_type": "probability",
        "color": "#55A868",
    },
    {
        "key": "svm",
        "display_name": "Linear SVM",
        "artifact_path": MODELS_DIR / "traditional" / "linear_svm_tfidf.joblib",
        "metadata_path": EXPERIMENTS_DIR / "traditional" / "linear_svm_metadata.json",
        "score_type": "decision_function",
        "color": "#DD8452",
    },
]


def mcnemar_test(y_true: Any, pred_a: Any, pred_b: Any) -> dict[str, Any]:
    """Paired McNemar's test comparing two binary classifiers on identical samples.

    Null hypothesis (H0): The two models have the same error rate on the
    validation set (i.e., discordant counts ``b`` and ``c`` are equal in expectation).
    Uses exact binomial test when ``b + c < 25``, otherwise continuity-corrected
    chi-squared (Edwards' correction, df=1).
    """
    yt = np.asarray(y_true)
    pa = np.asarray(pred_a)
    pb = np.asarray(pred_b)
    if not (yt.shape == pa.shape == pb.shape) or yt.ndim != 1:
        raise ValueError("y_true, pred_a, and pred_b must be 1D arrays of equal length")

    a_ok = pa == yt
    b_ok = pb == yt
    b_count = int(np.sum(a_ok & ~b_ok))  # A correct, B wrong
    c_count = int(np.sum(~a_ok & b_ok))  # A wrong, B correct
    n_disc = b_count + c_count

    if n_disc == 0:
        return {
            "a_correct_b_wrong": 0,
            "a_wrong_b_correct": 0,
            "discordant_total": 0,
            "method": "exact_degenerate",
            "statistic": 0.0,
            "p_value": 1.0,
        }

    if n_disc < 25:
        res = binomtest(min(b_count, c_count), n=n_disc, p=0.5, alternative="two-sided")
        return {
            "a_correct_b_wrong": b_count,
            "a_wrong_b_correct": c_count,
            "discordant_total": n_disc,
            "method": "exact_binomial",
            "statistic": float(min(b_count, c_count)),
            "p_value": float(res.pvalue),
        }

    stat = float(((abs(b_count - c_count) - 1.0) ** 2) / n_disc)
    pval = float(chi2.sf(stat, df=1))
    return {
        "a_correct_b_wrong": b_count,
        "a_wrong_b_correct": c_count,
        "discordant_total": n_disc,
        "method": "chi2_continuity_corrected",
        "statistic": stat,
        "p_value": pval,
    }


def apply_holm_bonferroni(p_values: list[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down multiple-comparison correction."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adjusted = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, (m - rank) * float(p_values[idx]))
        running_max = max(running_max, adj)
        adjusted[idx] = running_max
    return adjusted.tolist()


def build_error_analysis_frame(
    val_df: pd.DataFrame,
    preds_map: dict[str, np.ndarray],
    scores_map: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Construct the row-level validation error analysis DataFrame."""
    err_df = pd.DataFrame(
        {
            "file_path": val_df["file_path"].values,
            "review_preview": val_df["review"].str.slice(0, 300).values,
            "word_count": val_df["review"].str.split().str.len().astype(int).values,
            "char_count": val_df["review"].str.len().astype(int).values,
            "actual": val_df["sentiment"].astype(int).values,
            "lr_pred": preds_map["lr"].astype(int),
            "nb_pred": preds_map["nb"].astype(int),
            "svm_pred": preds_map["svm"].astype(int),
            "lr_proba": scores_map["lr"].astype(float),
            "nb_proba": scores_map["nb"].astype(float),
            "svm_score": scores_map["svm"].astype(float),
        }
    )

    for k in ("lr", "nb", "svm"):
        err_df[f"{k}_correct"] = err_df[f"{k}_pred"] == err_df["actual"]

    err_df["n_models_wrong"] = (
        (~err_df["lr_correct"]).astype(int)
        + (~err_df["nb_correct"]).astype(int)
        + (~err_df["svm_correct"]).astype(int)
    )
    err_df["error_category"] = err_df["n_models_wrong"].map(
        {
            0: "all_correct",
            1: "single_model_error",
            2: "two_model_error",
            3: "all_three_wrong",
        }
    )
    return err_df


def _save_all_figures(
    comp_df: pd.DataFrame,
    err_df: pd.DataFrame,
    y_val: np.ndarray,
    scores_map: dict[str, np.ndarray],
    cm_map: dict[str, np.ndarray],
    figures_dir: Path,
) -> list[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved: list[str] = []
    palette = {s["display_name"]: s["color"] for s in MODEL_SPECS}

    # 1. Accuracy Comparison
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    bars = ax.bar(comp_df["model"], comp_df["accuracy"], color=[palette[m] for m in comp_df["model"]], width=0.5)
    ax.set_title("Validation Accuracy Comparison (Traditional ML)", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.set_ylim(0.80, 0.94)
    for bar, val in zip(bars, comp_df["accuracy"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.0025, f"{val:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    sns.despine(ax=ax, top=True, right=True)
    plt.tight_layout()
    p = figures_dir / "01_accuracy_comparison.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(str(p))

    # 2. Precision, Recall, F1 Comparison
    prf_df = comp_df.melt(
        id_vars="model", value_vars=["precision", "recall", "f1"], var_name="Metric", value_name="Score"
    )
    prf_df["Metric"] = prf_df["Metric"].map({"precision": "Precision", "recall": "Recall", "f1": "F1-score"})
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    sns.barplot(data=prf_df, x="Metric", y="Score", hue="model", palette=palette, ax=ax)
    ax.set_title("Precision, Recall & F1-score Comparison (Validation)", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_ylim(0.80, 0.94)
    ax.legend(title="Model", frameon=True)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=8.5)
    sns.despine(ax=ax, top=True, right=True)
    plt.tight_layout()
    p = figures_dir / "02_precision_recall_f1_comparison.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(str(p))

    # 3. Combined ROC Curves
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    for spec in MODEL_SPECS:
        k = spec["key"]
        fpr, tpr, _ = roc_curve(y_val, scores_map[k])
        auc_val = float(comp_df.loc[comp_df["model"] == spec["display_name"], "roc_auc"].iloc[0])
        suffix = " (margin)" if spec["score_type"] == "decision_function" else " (proba)"
        ax.plot(fpr, tpr, color=spec["color"], linewidth=2.1, label=f"{spec['display_name']}{suffix} — AUC={auc_val:.4f}")
    ax.plot([0, 1], [0, 1], color="#888888", linestyle="--", linewidth=1.1, label="Random (AUC=0.5000)")
    ax.set_title("Combined ROC Curves — Traditional ML Models (Validation)", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    sns.despine(ax=ax, top=True, right=True)
    plt.tight_layout()
    p = figures_dir / "03_roc_curves_combined.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(str(p))

    # 4. Side-by-side Confusion Matrices
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    for ax, spec in zip(axes, MODEL_SPECS):
        cm = cm_map[spec["key"]]
        sns.heatmap(
            cm,
            annot=True,
            fmt=",d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred Neg", "Pred Pos"],
            yticklabels=["Act Neg", "Act Pos"],
            annot_kws={"size": 11, "weight": "bold"},
            ax=ax,
        )
        ax.set_title(spec["display_name"], fontsize=11.5, fontweight="bold", pad=8)
    fig.suptitle("Confusion Matrix Comparison (Validation, n=4,956)", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    p = figures_dir / "04_confusion_matrices_side_by_side.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p))

    # 5. Training Time Comparison
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    bars = ax.bar(comp_df["model"], comp_df["training_time_sec"], color=[palette[m] for m in comp_df["model"]], width=0.5)
    ax.set_title("Training Time Comparison (from Saved Metadata)", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_ylabel("Training Time (seconds)", fontsize=11)
    ax.set_ylim(0, comp_df["training_time_sec"].max() * 1.25)
    for bar, val in zip(bars, comp_df["training_time_sec"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.08, f"{val:.3f}s", ha="center", va="bottom", fontsize=10, fontweight="bold")
    sns.despine(ax=ax, top=True, right=True)
    plt.tight_layout()
    p = figures_dir / "05_training_time_comparison.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(str(p))

    # 6. Inference Latency Comparison
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    bars = ax.bar(comp_df["model"], comp_df["avg_latency_ms"], color=[palette[m] for m in comp_df["model"]], width=0.5)
    ax.set_title("Validation Inference Latency per Review", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_ylabel("Avg Latency (ms / review)", fontsize=11)
    ax.set_ylim(0, comp_df["avg_latency_ms"].max() * 1.28)
    for bar, val in zip(bars, comp_df["avg_latency_ms"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.003, f"{val:.4f} ms", ha="center", va="bottom", fontsize=10, fontweight="bold")
    sns.despine(ax=ax, top=True, right=True)
    plt.tight_layout()
    p = figures_dir / "06_inference_latency_comparison.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(str(p))

    # 7. Individual Error Count Comparison (FP vs FN)
    err_comp_rows = []
    for _, row in comp_df.iterrows():
        err_comp_rows.append({"model": row["model"], "Error Type": "False Positives", "Count": row["fp"]})
        err_comp_rows.append({"model": row["model"], "Error Type": "False Negatives", "Count": row["fn"]})
    ec_df = pd.DataFrame(err_comp_rows)
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    sns.barplot(data=ec_df, x="model", y="Count", hue="Error Type", palette={"False Positives": "#C44E52", "False Negatives": "#8172B3"}, ax=ax)
    ax.set_title("Validation Error Breakdown: False Positives vs. False Negatives", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_ylabel("Number of Errors", fontsize=11)
    ax.set_ylim(0, ec_df["Count"].max() * 1.22)
    for container in ax.containers:
        ax.bar_label(container, fmt="%d", padding=3, fontsize=9.5, fontweight="bold")
    sns.despine(ax=ax, top=True, right=True)
    plt.tight_layout()
    p = figures_dir / "07_error_counts_fp_fn.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(str(p))

    # 8. Shared vs Individual Errors
    cat_order = ["single_model_error", "two_model_error", "all_three_wrong"]
    cat_labels = ["1 Model Wrong", "2 Models Wrong", "All 3 Wrong"]
    cat_counts = [int((err_df["error_category"] == c).sum()) for c in cat_order]
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    bars = ax.bar(cat_labels, cat_counts, color=["#64B5CD", "#DD8452", "#C44E52"], width=0.52)
    ax.set_title("Shared vs. Individual Misclassifications (Validation)", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_ylabel("Number of Validation Reviews", fontsize=11)
    ax.set_ylim(0, max(cat_counts) * 1.2)
    for bar, val in zip(bars, cat_counts):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 6, f"{val:,}", ha="center", va="bottom", fontsize=10.5, fontweight="bold")
    sns.despine(ax=ax, top=True, right=True)
    plt.tight_layout()
    p = figures_dir / "08_shared_vs_individual_errors.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(str(p))

    # 9. Confidence Distribution: Correct vs Incorrect (3 panels)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    score_cols = [("lr", "lr_proba", "LR P(pos)"), ("nb", "nb_proba", "NB P(pos)"), ("svm", "svm_score", "SVM Margin")]
    for ax, (k, scol, xlabel) in zip(axes, score_cols):
        ok_vals = err_df.loc[err_df[f"{k}_correct"], scol]
        bad_vals = err_df.loc[~err_df[f"{k}_correct"], scol]
        sns.histplot(ok_vals, bins=30, stat="density", element="step", color="#55A868", alpha=0.45, label="Correct", ax=ax)
        sns.histplot(bad_vals, bins=30, stat="density", element="step", color="#C44E52", alpha=0.45, label="Incorrect", ax=ax)
        ax.set_title(xlabel, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Score (model-specific scale)", fontsize=10)
        ax.legend(frameon=True, fontsize=8.5)
        sns.despine(ax=ax, top=True, right=True)
    fig.suptitle("Score Distribution: Correct vs. Incorrect Predictions (Val)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    p = figures_dir / "09_confidence_correct_vs_incorrect.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p))

    # 10. Review Length vs Misclassification Rate
    bins = [0, 75, 150, 250, 400, 600, 5000]
    labels = ["1-75", "76-150", "151-250", "251-400", "401-600", "601+"]
    tmp = err_df.copy()
    tmp["len_bin"] = pd.cut(tmp["word_count"], bins=bins, labels=labels, right=True)
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for spec in MODEL_SPECS:
        k = spec["key"]
        rates = tmp.groupby("len_bin", observed=False)[f"{k}_correct"].apply(lambda s: (1.0 - s.mean()) * 100.0)
        ax.plot(labels, rates.values, marker="o", linewidth=2.0, color=spec["color"], label=spec["display_name"])
    ax.set_title("Misclassification Rate by Review Length Bin (Validation)", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("Review Word Count Bin", fontsize=11)
    ax.set_ylabel("Error Rate (%)", fontsize=11)
    ax.legend(frameon=True)
    sns.despine(ax=ax, top=True, right=True)
    plt.tight_layout()
    p = figures_dir / "10_length_vs_error_rate.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(str(p))

    return saved


def run_traditional_ml_comparison(
    val_path: Path | str = PHASE4_VAL_PATH,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    figures_dir: Path | str = DEFAULT_FIGURES_DIR,
) -> dict[str, Any]:
    """Load saved artifacts, compare on validation set, run McNemar's tests & save outputs."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path(figures_dir)

    val_df = load_cleaned_parquet(val_path)
    y_val = val_df["sentiment"].to_numpy(dtype=int)
    X_val = val_df["review"].tolist()

    comp_rows: list[dict[str, Any]] = []
    preds_map: dict[str, np.ndarray] = {}
    scores_map: dict[str, np.ndarray] = {}
    cm_map: dict[str, np.ndarray] = {}

    for spec in MODEL_SPECS:
        k = spec["key"]
        artifact = load_artifact(spec["artifact_path"])
        meta = json.loads(Path(spec["metadata_path"]).read_text(encoding="utf-8"))

        vec = artifact["vectorizer"]
        model = artifact["model"]

        t0 = time.perf_counter()
        X_vec = vec.transform(X_val)
        y_pred = np.asarray(model.predict(X_vec), dtype=int)
        if spec["score_type"] == "probability":
            pos_idx = list(model.classes_).index(POSITIVE_LABEL)
            y_score = np.asarray(model.predict_proba(X_vec)[:, pos_idx], dtype=float)
        else:
            y_score = np.asarray(model.decision_function(X_vec), dtype=float)
        inf_time = time.perf_counter() - t0
        avg_ms = (inf_time / len(X_val)) * 1000.0

        metrics = compute_binary_metrics(y_val, y_pred, y_score=y_score, pos_label=POSITIVE_LABEL)
        cm = np.asarray(metrics["confusion_matrix"])
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

        preds_map[k] = y_pred
        scores_map[k] = y_score
        cm_map[k] = cm

        comp_rows.append(
            {
                "model": spec["display_name"],
                "key": k,
                "accuracy": round(metrics["accuracy"], 6),
                "precision": round(metrics["precision"], 6),
                "recall": round(metrics["recall"], 6),
                "f1": round(metrics["f1"], 6),
                "roc_auc": round(float(metrics["roc_auc"]), 6),
                "tp": tp,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "total_errors": fp + fn,
                "training_time_sec": float(meta["training_time_sec"]),
                "val_inference_time_sec": round(float(inf_time), 4),
                "avg_latency_ms": round(float(avg_ms), 4),
                "n_features": int(meta["n_features"]),
            }
        )

    comp_df = pd.DataFrame(comp_rows)
    comp_csv = out_dir / "traditional_ml_comparison.csv"
    comp_df.to_csv(comp_csv, index=False)

    err_df = build_error_analysis_frame(val_df, preds_map, scores_map)
    err_parquet = out_dir / "validation_error_analysis.parquet"
    err_df.to_parquet(err_parquet, index=False)

    # Shared vs individual error counts
    cat_counts = err_df["error_category"].value_counts().to_dict()
    shared_summary = {
        "all_correct": int(cat_counts.get("all_correct", 0)),
        "single_model_error": int(cat_counts.get("single_model_error", 0)),
        "two_model_error": int(cat_counts.get("two_model_error", 0)),
        "all_three_wrong": int(cat_counts.get("all_three_wrong", 0)),
    }

    # Confidence & uncertainty summary
    uncertainty_summary = {
        "lr_uncertain_045_055": int(((err_df["lr_proba"] >= 0.45) & (err_df["lr_proba"] <= 0.55)).sum()),
        "nb_uncertain_045_055": int(((err_df["nb_proba"] >= 0.45) & (err_df["nb_proba"] <= 0.55)).sum()),
        "svm_uncertain_abs_010": int((err_df["svm_score"].abs() <= 0.10).sum()),
        "lr_high_conf_wrong_090": int(((~err_df["lr_correct"]) & ((err_df["lr_proba"] >= 0.90) | (err_df["lr_proba"] <= 0.10))).sum()),
        "nb_high_conf_wrong_090": int(((~err_df["nb_correct"]) & ((err_df["nb_proba"] >= 0.90) | (err_df["nb_proba"] <= 0.10))).sum()),
        "svm_high_conf_wrong_100": int(((~err_df["svm_correct"]) & (err_df["svm_score"].abs() >= 1.0)).sum()),
    }

    # McNemar's paired tests + Holm-Bonferroni correction
    pairs = [("lr", "nb"), ("lr", "svm"), ("nb", "svm")]
    raw_tests = []
    for a, b in pairs:
        res = mcnemar_test(y_val, preds_map[a], preds_map[b])
        res["pair"] = f"{a}_vs_{b}"
        raw_tests.append(res)
    adj_pvals = apply_holm_bonferroni([r["p_value"] for r in raw_tests])
    for r, ap in zip(raw_tests, adj_pvals):
        r["p_value_holm"] = float(ap)
        r["significant_005_holm"] = bool(ap < 0.05)

    saved_figs = _save_all_figures(comp_df, err_df, y_val, scores_map, cm_map, fig_dir)

    summary = {
        "evaluation_split": "validation_only (n=4,956)",
        "comparison_table": comp_rows,
        "shared_error_summary": shared_summary,
        "uncertainty_summary": uncertainty_summary,
        "mcnemar_tests": raw_tests,
        "comparison_csv": str(comp_csv),
        "error_analysis_parquet": str(err_parquet),
        "figures": saved_figs,
    }
    comp_json = out_dir / "traditional_ml_comparison.json"
    comp_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_traditional_ml_comparison()
    print("=== UNIFIED COMPARISON TABLE (VALIDATION ONLY) ===")
    print(pd.DataFrame(res["comparison_table"]).to_string(index=False))
    print("\n=== SHARED VS INDIVIDUAL ERRORS ===")
    print(res["shared_error_summary"])
    print("\n=== UNCERTAINTY & HIGH-CONFIDENCE ERRORS ===")
    print(res["uncertainty_summary"])
    print("\n=== MCNEMAR PAIRED TESTS (HOLM-BONFERRONI CORRECTED) ===")
    for t in res["mcnemar_tests"]:
        print(f"  {t['pair']:<10} | b={t['a_correct_b_wrong']:>3}, c={t['a_wrong_b_correct']:>3} | {t['method']} | stat={t['statistic']:.4f} | p={t['p_value']:.4e} | p_holm={t['p_value_holm']:.4e} | sig={t['significant_005_holm']}")
    print(f"\nSaved {len(res['figures'])} figures to {DEFAULT_FIGURES_DIR}")
