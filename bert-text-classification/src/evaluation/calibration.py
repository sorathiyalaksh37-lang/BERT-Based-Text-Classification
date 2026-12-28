"""Confidence calibration metrics, analysis, and visualization utilities.

Supports Expected Calibration Error (ECE using max-class confidence and
prediction correctness across equal-width bins), Maximum Calibration Error (MCE),
Brier score, Log Loss, PR-AUC, confidence distribution summaries, and
matplotlib reliability/confidence plots.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_curve,
)

from src.config.settings import NEGATIVE_LABEL, POSITIVE_LABEL
from src.evaluation.classification_metrics import compute_binary_metrics


def _validate_probabilities(probs: np.ndarray) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"probs must have shape (N, 2), got {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError("probs must not be empty")
    if np.isnan(arr).any() or np.isinf(arr).any():
        raise ValueError("probs must not contain NaN or infinite values")
    if (arr < -1e-7).any() or (arr > 1.0 + 1e-7).any():
        raise ValueError("probs values must lie in [0, 1]")
    row_sums = arr.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-4):
        raise ValueError("Each probability pair in probs must sum to approximately 1.0")
    return np.clip(arr, 0.0, 1.0)


def compute_ece(
    y_true: Any,
    probs: Any,
    n_bins: int = 15,
) -> tuple[float, float, list[dict[str, Any]]]:
    """Compute Expected Calibration Error (ECE) and MCE using max-class confidence.

    Method:
        - Confidence for sample i: ``c_i = max(p_{i,0}, p_{i,1})``.
        - Predicted label for sample i: ``y_hat_i = argmax(p_i)``.
        - Correctness indicator: ``acc_i = 1(y_hat_i == y_true_i)``.
        - Partition ``[0.0, 1.0]`` into ``n_bins`` equal-width bins.
        - ``ECE = sum_b (|B_b| / N) * |acc(B_b) - conf(B_b)|``.
        - ``MCE = max_b |acc(B_b) - conf(B_b)|`` over non-empty bins.

    Returns:
        ``(ece, mce, bin_details)``
    """
    if not isinstance(n_bins, int) or isinstance(n_bins, bool) or n_bins < 1:
        raise ValueError(f"n_bins must be a positive integer, got {n_bins!r}")

    yt = np.asarray(y_true, dtype=np.int64)
    p = _validate_probabilities(np.asarray(probs, dtype=np.float64))
    if yt.ndim != 1 or yt.shape[0] != p.shape[0]:
        raise ValueError(f"y_true shape {yt.shape} does not match probs length {p.shape[0]}")

    confidences = np.max(p, axis=1)
    predictions = np.argmax(p, axis=1)
    correctness = (predictions == yt).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    n_samples = len(yt)
    ece = 0.0
    mce = 0.0
    bins: list[dict[str, Any]] = []

    for idx in range(n_bins):
        low = float(bin_edges[idx])
        high = float(bin_edges[idx + 1])
        if idx == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)

        count = int(np.sum(in_bin))
        if count > 0:
            avg_conf = float(np.mean(confidences[in_bin]))
            avg_acc = float(np.mean(correctness[in_bin]))
            abs_gap = abs(avg_acc - avg_conf)
            proportion = count / n_samples
            ece += proportion * abs_gap
            mce = max(mce, abs_gap)
        else:
            avg_conf = None
            avg_acc = None
            abs_gap = None
            proportion = 0.0

        bins.append(
            {
                "bin_index": idx,
                "bin_lower": round(low, 6),
                "bin_upper": round(high, 6),
                "count": count,
                "proportion": round(proportion, 6),
                "avg_confidence": round(avg_conf, 6) if avg_conf is not None else None,
                "avg_accuracy": round(avg_acc, 6) if avg_acc is not None else None,
                "abs_gap": round(abs_gap, 6) if abs_gap is not None else None,
            }
        )

    return float(ece), float(mce), bins


def compute_brier_score(y_true: Any, y_prob_pos: Any) -> float:
    """Compute Brier score for binary positive-class probabilities."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob_pos, dtype=np.float64)
    return float(brier_score_loss(yt, yp))


def compute_log_loss(y_true: Any, y_prob_pos: Any) -> float:
    """Compute binary cross-entropy / log loss."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.clip(np.asarray(y_prob_pos, dtype=np.float64), 1e-15, 1.0 - 1e-15)
    return float(log_loss(yt, yp, labels=[NEGATIVE_LABEL, POSITIVE_LABEL]))


def compute_pr_auc(y_true: Any, y_prob_pos: Any) -> float:
    """Compute Precision-Recall AUC (Average Precision)."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob_pos, dtype=np.float64)
    return float(average_precision_score(yt, yp))


def compute_calibration_metrics(
    y_true: Any,
    probs: Any,
    n_bins: int = 15,
    pos_label: int = POSITIVE_LABEL,
) -> dict[str, Any]:
    """Compute classification + calibration metrics from ``(N, 2)`` probabilities."""
    yt = np.asarray(y_true, dtype=np.int64)
    p = _validate_probabilities(np.asarray(probs, dtype=np.float64))
    y_pred = np.argmax(p, axis=1)
    y_prob_pos = p[:, pos_label]

    cls_metrics = compute_binary_metrics(yt, y_pred, y_score=y_prob_pos, pos_label=pos_label)
    ece, mce, ece_bins = compute_ece(yt, p, n_bins=n_bins)

    return {
        "num_samples": int(len(yt)),
        "accuracy": float(cls_metrics["accuracy"]),
        "precision": float(cls_metrics["precision"]),
        "recall": float(cls_metrics["recall"]),
        "f1": float(cls_metrics["f1"]),
        "roc_auc": float(cls_metrics["roc_auc"]) if cls_metrics["roc_auc"] is not None else None,
        "pr_auc": compute_pr_auc(yt, y_prob_pos),
        "ece": ece,
        "mce": mce,
        "brier_score": compute_brier_score(yt, y_prob_pos),
        "log_loss": compute_log_loss(yt, y_prob_pos),
        "ece_n_bins": int(n_bins),
        "ece_method": "max_class_probability_equal_width_bins",
        "confusion_matrix": cls_metrics["confusion_matrix"],
        "ece_bins": ece_bins,
    }


def _summarize_array(arr: np.ndarray) -> dict[str, Any]:
    if arr.size == 0:
        return {"count": 0}
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "max": float(np.max(arr)),
    }


def analyze_confidence(
    y_true: Any,
    probs: Any,
    high_conf_threshold: float = 0.90,
) -> dict[str, Any]:
    """Analyze confidence distributions for correct vs. incorrect predictions."""
    if not (0.0 <= high_conf_threshold <= 1.0):
        raise ValueError(f"high_conf_threshold must be in [0, 1], got {high_conf_threshold}")

    yt = np.asarray(y_true, dtype=np.int64)
    p = _validate_probabilities(np.asarray(probs, dtype=np.float64))
    y_pred = np.argmax(p, axis=1)
    confidences = np.max(p, axis=1)
    correct_mask = y_pred == yt
    incorrect_mask = ~correct_mask

    high_conf_errors = int(np.sum(incorrect_mask & (confidences >= high_conf_threshold)))
    total = int(len(yt))
    n_errors = int(np.sum(incorrect_mask))

    return {
        "total_samples": total,
        "overall_confidence": _summarize_array(confidences),
        "correct_predictions": _summarize_array(confidences[correct_mask]),
        "incorrect_predictions": _summarize_array(confidences[incorrect_mask]),
        "high_confidence_threshold": float(high_conf_threshold),
        "high_confidence_incorrect_count": high_conf_errors,
        "high_confidence_incorrect_pct_of_errors": (
            float(high_conf_errors / n_errors * 100.0) if n_errors > 0 else 0.0
        ),
        "high_confidence_incorrect_pct_of_total": float(high_conf_errors / total * 100.0),
        "predicted_class_counts": {
            "negative_0": int(np.sum(y_pred == NEGATIVE_LABEL)),
            "positive_1": int(np.sum(y_pred == POSITIVE_LABEL)),
        },
        "actual_class_counts": {
            "negative_0": int(np.sum(yt == NEGATIVE_LABEL)),
            "positive_1": int(np.sum(yt == POSITIVE_LABEL)),
        },
    }


def plot_confidence_distribution(
    confidences: np.ndarray,
    is_correct: np.ndarray,
    output_path: Path | str,
    title: str = "Baseline BERT Prediction Confidence Distribution",
) -> Path:
    """Plot histogram of max-class confidence split by correctness."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.linspace(0.5, 1.0, 21)
    ax.hist(
        confidences[is_correct == 1],
        bins=bins,
        alpha=0.65,
        label=f"Correct (n={int(np.sum(is_correct == 1))})",
        color="#2e7d32",
        edgecolor="white",
    )
    ax.hist(
        confidences[is_correct == 0],
        bins=bins,
        alpha=0.75,
        label=f"Incorrect (n={int(np.sum(is_correct == 0))})",
        color="#c62828",
        edgecolor="white",
    )
    ax.set_title(title)
    ax.set_xlabel("Prediction Confidence (max softmax probability)")
    ax.set_ylabel("Number of Reviews")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_reliability_diagram(
    ece_bins: list[dict[str, Any]],
    ece: float,
    output_path: Path | str,
    title: str = "Baseline BERT Reliability Diagram (15 Bins)",
) -> Path:
    """Plot reliability diagram comparing bin confidence vs. empirical accuracy."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    non_empty = [b for b in ece_bins if b["count"] > 0]
    centers = [(b["bin_lower"] + b["bin_upper"]) / 2.0 for b in non_empty]
    accs = [b["avg_accuracy"] for b in non_empty]
    confs = [b["avg_confidence"] for b in non_empty]
    width = 1.0 / len(ece_bins)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "--", color="#555555", label="Perfect calibration")
    ax.bar(
        centers,
        accs,
        width=width * 0.85,
        alpha=0.75,
        color="#1565c0",
        edgecolor="white",
        label="Empirical accuracy",
    )
    ax.plot(confs, accs, "o-", color="#ef6c00", markersize=5, label="Bin mean confidence")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_title(f"{title} — ECE = {ece:.4f}")
    ax.set_xlabel("Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_confidence_vs_correctness(
    confidences: np.ndarray,
    is_correct: np.ndarray,
    output_path: Path | str,
    title: str = "Confidence vs. Prediction Correctness",
) -> Path:
    """Plot boxplot + summary stats comparing confidence for correct vs. incorrect predictions."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    correct_conf = confidences[is_correct == 1]
    incorrect_conf = confidences[is_correct == 0]

    fig, ax = plt.subplots(figsize=(7, 5))
    bp = ax.boxplot(
        [correct_conf, incorrect_conf],
        tick_labels=[
            f"Correct\n(n={len(correct_conf)}, mean={np.mean(correct_conf):.3f})",
            f"Incorrect\n(n={len(incorrect_conf)}, mean={np.mean(incorrect_conf):.3f})",
        ],
        patch_artist=True,
    )
    colors = ["#a5d6a7", "#ef9a9a"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)

    ax.axhline(0.90, linestyle="--", color="#b71c1c", alpha=0.7, label="High-confidence threshold (0.90)")
    ax.set_ylim(0.45, 1.02)
    ax.set_title(title)
    ax.set_ylabel("Prediction Confidence")
    ax.legend(loc="lower left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _validate_logits_2d(logits: Any) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"logits must have shape (N, 2), got {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError("logits must not be empty")
    if not np.isfinite(arr).all():
        raise ValueError("logits must contain only finite values")
    return arr.copy()


def _validate_binary_targets(labels: Any, expected_len: int) -> np.ndarray:
    arr = np.asarray(labels)
    if arr.ndim != 1 or arr.shape[0] != expected_len:
        raise ValueError(
            f"labels must be 1-dimensional with length {expected_len}, got shape {arr.shape}"
        )
    if np.issubdtype(arr.dtype, np.floating) and np.isnan(arr).any():
        raise ValueError("labels must not contain NaN")
    unique = set(arr.tolist())
    if not unique.issubset({NEGATIVE_LABEL, POSITIVE_LABEL}):
        invalid = sorted(unique - {NEGATIVE_LABEL, POSITIVE_LABEL})
        raise ValueError(f"labels must be binary {{0, 1}}, got invalid value(s): {invalid}")
    return arr.astype(np.int64, copy=True)


class TemperatureScaler:
    """Post-hoc temperature scaling for binary classification logits.

    Learns a single positive scalar temperature ``T > 0`` by minimizing
    negative log-likelihood (cross-entropy) on validation logits while keeping
    all model parameters untouched.
    """

    def __init__(self, temperature: float = 1.0) -> None:
        if not np.isfinite(temperature) or temperature <= 0.0:
            raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")
        self.temperature: float = float(temperature)
        self.optimization_info: dict[str, Any] = {}
        self.is_fitted: bool = False

    def fit(
        self,
        logits: Any,
        labels: Any,
        max_iter: int = 100,
        lr: float = 0.05,
    ) -> "TemperatureScaler":
        """Fit scalar temperature ``T > 0`` on raw validation logits via L-BFGS."""
        logits_np = _validate_logits_2d(logits)
        labels_np = _validate_binary_targets(labels, expected_len=logits_np.shape[0])

        logits_t = torch.tensor(logits_np, dtype=torch.float64, device="cpu")
        labels_t = torch.tensor(labels_np, dtype=torch.long, device="cpu")
        criterion = torch.nn.CrossEntropyLoss()

        with torch.no_grad():
            nll_before = float(criterion(logits_t, labels_t).item())

        # Parameterize in log-space so T = exp(log_temp) is strictly positive
        log_temp = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64, device="cpu"))
        optimizer = torch.optim.LBFGS(
            [log_temp],
            lr=lr,
            max_iter=max_iter,
            line_search_fn="strong_wolfe",
        )

        eval_count = 0

        def _closure() -> torch.Tensor:
            nonlocal eval_count
            eval_count += 1
            optimizer.zero_grad()
            temp = torch.exp(log_temp)
            loss = criterion(logits_t / temp, labels_t)
            loss.backward()
            return loss

        optimizer.step(_closure)

        with torch.no_grad():
            learned_temp = float(torch.exp(log_temp).item())
            nll_after = float(criterion(logits_t / learned_temp, labels_t).item())

        if not np.isfinite(learned_temp) or learned_temp <= 0.0:
            raise RuntimeError(f"Optimization produced invalid temperature: {learned_temp!r}")

        # Safeguard against non-improving optimization
        if nll_after > nll_before + 1e-7:
            learned_temp = 1.0
            nll_after = nll_before

        self.temperature = learned_temp
        self.is_fitted = True
        self.optimization_info = {
            "optimizer": "LBFGS",
            "line_search": "strong_wolfe",
            "max_iter": int(max_iter),
            "lr": float(lr),
            "num_closure_evals": int(eval_count),
            "initial_temperature": 1.0,
            "learned_temperature": float(learned_temp),
            "nll_before": float(nll_before),
            "nll_after": float(nll_after),
            "nll_reduction": float(nll_before - nll_after),
            "converged": bool(np.isfinite(nll_after) and nll_after <= nll_before + 1e-7),
            "num_samples": int(logits_np.shape[0]),
        }
        return self

    def transform(self, logits: Any) -> np.ndarray:
        """Scale logits by ``1 / T`` without modifying the input array."""
        logits_np = _validate_logits_2d(logits)
        return logits_np / self.temperature

    def predict_proba(self, logits: Any) -> np.ndarray:
        """Return calibrated softmax probabilities ``softmax(logits / T)``."""
        scaled = self.transform(logits)
        logits_t = torch.tensor(scaled, dtype=torch.float64, device="cpu")
        probs = torch.softmax(logits_t, dim=-1).numpy()
        return probs

    def to_dict(self) -> dict[str, Any]:
        """Serialize learned temperature and optimization metadata."""
        return {
            "temperature": float(self.temperature),
            "is_fitted": bool(self.is_fitted),
            "optimization": dict(self.optimization_info),
        }

    def save(self, output_path: Path | str) -> Path:
        """Save scaler state as JSON."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: Path | str) -> "TemperatureScaler":
        """Load a saved ``TemperatureScaler`` from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        scaler = cls(temperature=float(data["temperature"]))
        scaler.is_fitted = bool(data.get("is_fitted", True))
        scaler.optimization_info = dict(data.get("optimization", {}))
        return scaler


def analyze_high_confidence_errors(
    y_true: Any,
    probs: Any,
    thresholds: tuple[float, ...] = (0.90, 0.95, 0.99),
) -> dict[str, Any]:
    """Analyze high-confidence error counts at multiple thresholds and by class."""
    yt = np.asarray(y_true, dtype=np.int64)
    p = _validate_probabilities(np.asarray(probs, dtype=np.float64))
    y_pred = np.argmax(p, axis=1)
    confidences = np.max(p, axis=1)
    incorrect_mask = y_pred != yt
    n_total = int(len(yt))
    n_errors = int(np.sum(incorrect_mask))

    by_threshold: dict[str, dict[str, Any]] = {}
    for thr in thresholds:
        cnt = int(np.sum(incorrect_mask & (confidences >= thr)))
        by_threshold[f"{thr:.2f}"] = {
            "threshold": float(thr),
            "error_count": cnt,
            "pct_of_errors": float(cnt / n_errors * 100.0) if n_errors > 0 else 0.0,
            "pct_of_total": float(cnt / n_total * 100.0),
        }

    neg_mask = y_pred == NEGATIVE_LABEL
    pos_mask = y_pred == POSITIVE_LABEL
    return {
        "total_samples": n_total,
        "total_errors": n_errors,
        "by_threshold": by_threshold,
        "by_predicted_class": {
            "negative_0": _summarize_array(confidences[neg_mask]),
            "positive_1": _summarize_array(confidences[pos_mask]),
        },
    }


def compare_calibration(
    y_true: Any,
    baseline_probs: Any,
    calibrated_probs: Any,
    n_bins: int = 15,
    high_conf_thresholds: tuple[float, ...] = (0.90, 0.95, 0.99),
    low_pop_threshold: int = 30,
) -> dict[str, Any]:
    """Compare baseline and calibrated predictions on aligned validation samples."""
    yt = np.asarray(y_true, dtype=np.int64)
    base_p = _validate_probabilities(np.asarray(baseline_probs, dtype=np.float64))
    cal_p = _validate_probabilities(np.asarray(calibrated_probs, dtype=np.float64))
    if base_p.shape != cal_p.shape or yt.shape[0] != base_p.shape[0]:
        raise ValueError("y_true, baseline_probs, and calibrated_probs must have aligned lengths")

    base_preds = np.argmax(base_p, axis=1)
    cal_preds = np.argmax(cal_p, axis=1)
    predictions_unchanged = bool(np.array_equal(base_preds, cal_preds))

    base_metrics = compute_calibration_metrics(yt, base_p, n_bins=n_bins)
    cal_metrics = compute_calibration_metrics(yt, cal_p, n_bins=n_bins)

    base_conf = analyze_confidence(yt, base_p, high_conf_threshold=0.90)
    cal_conf = analyze_confidence(yt, cal_p, high_conf_threshold=0.90)

    base_hc = analyze_high_confidence_errors(yt, base_p, thresholds=high_conf_thresholds)
    cal_hc = analyze_high_confidence_errors(yt, cal_p, thresholds=high_conf_thresholds)

    bins_comparison: list[dict[str, Any]] = []
    for b_row, c_row in zip(base_metrics["ece_bins"], cal_metrics["ece_bins"]):
        bins_comparison.append(
            {
                "bin_index": b_row["bin_index"],
                "bin_lower": b_row["bin_lower"],
                "bin_upper": b_row["bin_upper"],
                "baseline_count": b_row["count"],
                "baseline_avg_confidence": b_row["avg_confidence"],
                "baseline_avg_accuracy": b_row["avg_accuracy"],
                "baseline_abs_gap": b_row["abs_gap"],
                "calibrated_count": c_row["count"],
                "calibrated_avg_confidence": c_row["avg_confidence"],
                "calibrated_avg_accuracy": c_row["avg_accuracy"],
                "calibrated_abs_gap": c_row["abs_gap"],
            }
        )

    def _bin_population_summary(ece_bins: list[dict[str, Any]]) -> dict[str, Any]:
        empty = [b["bin_index"] for b in ece_bins if b["count"] == 0]
        low_pop = [b["bin_index"] for b in ece_bins if 0 < b["count"] < low_pop_threshold]
        return {
            "empty_bin_count": len(empty),
            "empty_bin_indices": empty,
            "low_population_threshold": int(low_pop_threshold),
            "low_population_bin_count": len(low_pop),
            "low_population_bin_indices": low_pop,
        }

    return {
        "samples_evaluated": int(len(yt)),
        "predictions_unchanged": predictions_unchanged,
        "classification_metrics_unchanged": bool(
            np.isclose(base_metrics["accuracy"], cal_metrics["accuracy"])
            and np.isclose(base_metrics["f1"], cal_metrics["f1"])
            and np.isclose(base_metrics["roc_auc"], cal_metrics["roc_auc"])
        ),
        "baseline": {
            "metrics": base_metrics,
            "confidence_analysis": base_conf,
            "high_confidence_errors": base_hc,
            "bin_population": _bin_population_summary(base_metrics["ece_bins"]),
        },
        "calibrated": {
            "metrics": cal_metrics,
            "confidence_analysis": cal_conf,
            "high_confidence_errors": cal_hc,
            "bin_population": _bin_population_summary(cal_metrics["ece_bins"]),
        },
        "deltas": {
            "ece_delta": float(cal_metrics["ece"] - base_metrics["ece"]),
            "mce_delta": float(cal_metrics["mce"] - base_metrics["mce"]),
            "brier_score_delta": float(cal_metrics["brier_score"] - base_metrics["brier_score"]),
            "log_loss_delta": float(cal_metrics["log_loss"] - base_metrics["log_loss"]),
            "mean_confidence_delta": float(
                cal_conf["overall_confidence"]["mean"] - base_conf["overall_confidence"]["mean"]
            ),
        },
        "bins_comparison": bins_comparison,
    }


def plot_reliability_comparison(
    baseline_bins: list[dict[str, Any]],
    calibrated_bins: list[dict[str, Any]],
    baseline_ece: float,
    calibrated_ece: float,
    output_path: Path | str,
) -> Path:
    """Plot baseline vs. temperature-scaled reliability curves against ideal diagonal."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    b_non_empty = [b for b in baseline_bins if b["count"] > 0]
    c_non_empty = [b for b in calibrated_bins if b["count"] > 0]

    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot([0, 1], [0, 1], "--", color="#555555", label="Perfect calibration")
    ax.plot(
        [b["avg_confidence"] for b in b_non_empty],
        [b["avg_accuracy"] for b in b_non_empty],
        "o-",
        color="#c62828",
        linewidth=2,
        markersize=5,
        label=f"Baseline (ECE={baseline_ece:.4f})",
    )
    ax.plot(
        [c["avg_confidence"] for c in c_non_empty],
        [c["avg_accuracy"] for c in c_non_empty],
        "s-",
        color="#1565c0",
        linewidth=2,
        markersize=5,
        label=f"Temperature-Scaled (ECE={calibrated_ece:.4f})",
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Reliability Curve Comparison: Baseline vs. Temperature Scaling")
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_confidence_distribution_comparison(
    baseline_conf: np.ndarray,
    calibrated_conf: np.ndarray,
    output_path: Path | str,
) -> Path:
    """Plot overlapping histograms of baseline vs. calibrated prediction confidence."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    bins = np.linspace(0.5, 1.0, 21)
    ax.hist(
        baseline_conf,
        bins=bins,
        alpha=0.55,
        color="#c62828",
        edgecolor="white",
        label=f"Baseline (mean={np.mean(baseline_conf):.4f})",
    )
    ax.hist(
        calibrated_conf,
        bins=bins,
        alpha=0.55,
        color="#1565c0",
        edgecolor="white",
        label=f"Calibrated (mean={np.mean(calibrated_conf):.4f})",
    )
    ax.set_title("Prediction Confidence Distribution: Baseline vs. Temperature-Scaled")
    ax.set_xlabel("Prediction Confidence (max softmax probability)")
    ax.set_ylabel("Number of Validation Reviews")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_confidence_correctness_comparison(
    baseline_conf: np.ndarray,
    calibrated_conf: np.ndarray,
    is_correct: np.ndarray,
    output_path: Path | str,
) -> Path:
    """Plot side-by-side boxplots of correct vs. incorrect confidence before & after."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    data = [
        baseline_conf[is_correct == 1],
        calibrated_conf[is_correct == 1],
        baseline_conf[is_correct == 0],
        calibrated_conf[is_correct == 0],
    ]
    labels = [
        f"Base\nCorrect\n(μ={np.mean(data[0]):.3f})",
        f"Calibrated\nCorrect\n(μ={np.mean(data[1]):.3f})",
        f"Base\nIncorrect\n(μ={np.mean(data[2]):.3f})",
        f"Calibrated\nIncorrect\n(μ={np.mean(data[3]):.3f})",
    ]
    colors = ["#ef9a9a", "#90caf9", "#e57373", "#64b5f6"]

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
    ax.axhline(0.90, linestyle="--", color="#424242", alpha=0.7, label="0.90 threshold")
    ax.set_ylim(0.45, 1.02)
    ax.set_title("Confidence by Correctness: Baseline vs. Temperature-Scaled")
    ax.set_ylabel("Prediction Confidence")
    ax.legend(loc="lower left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_calibration_error_comparison(
    baseline_metrics: dict[str, Any],
    calibrated_metrics: dict[str, Any],
    output_path: Path | str,
) -> Path:
    """Plot bar chart comparing ECE, MCE, and Brier score before & after scaling."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    metric_names = ["ECE (15 bins)", "MCE (15 bins)", "Brier Score", "Log Loss"]
    base_vals = [
        baseline_metrics["ece"],
        baseline_metrics["mce"],
        baseline_metrics["brier_score"],
        baseline_metrics["log_loss"],
    ]
    cal_vals = [
        calibrated_metrics["ece"],
        calibrated_metrics["mce"],
        calibrated_metrics["brier_score"],
        calibrated_metrics["log_loss"],
    ]

    x = np.arange(len(metric_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8.5, 5))
    b1 = ax.bar(x - width / 2, base_vals, width, label="Baseline", color="#c62828", alpha=0.85)
    b2 = ax.bar(x + width / 2, cal_vals, width, label="Temperature-Scaled", color="#1565c0", alpha=0.85)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.4f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_names)
    ax.set_ylabel("Error / Loss (lower is better)")
    ax.set_title("Calibration Error & Probabilistic Loss Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_high_confidence_errors_comparison(
    baseline_hc: dict[str, Any],
    calibrated_hc: dict[str, Any],
    output_path: Path | str,
) -> Path:
    """Plot bar chart of high-confidence error counts at 0.90, 0.95, and 0.99."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    keys = sorted(baseline_hc["by_threshold"].keys())
    base_counts = [baseline_hc["by_threshold"][k]["error_count"] for k in keys]
    cal_counts = [calibrated_hc["by_threshold"][k]["error_count"] for k in keys]

    x = np.arange(len(keys))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7.5, 5))
    b1 = ax.bar(x - width / 2, base_counts, width, label="Baseline", color="#c62828", alpha=0.85)
    b2 = ax.bar(x + width / 2, cal_counts, width, label="Temperature-Scaled", color="#1565c0", alpha=0.85)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{int(h)}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([f"conf >= {k}" for k in keys])
    ax.set_ylabel("Number of Incorrect Predictions")
    ax.set_title("High-Confidence Errors Before vs. After Temperature Scaling")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_confidence_bins_comparison(
    bins_comparison: list[dict[str, Any]],
    output_path: Path | str,
) -> Path:
    """Plot sample counts and observed accuracy by confidence bin (baseline vs. calibrated)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    indices = np.array([b["bin_index"] for b in bins_comparison])
    labels = [f"[{b['bin_lower']:.2f},{b['bin_upper']:.2f}]" for b in bins_comparison]
    base_counts = [b["baseline_count"] for b in bins_comparison]
    cal_counts = [b["calibrated_count"] for b in bins_comparison]
    base_accs = [b["baseline_avg_accuracy"] if b["baseline_avg_accuracy"] is not None else np.nan for b in bins_comparison]
    cal_accs = [b["calibrated_avg_accuracy"] if b["calibrated_avg_accuracy"] is not None else np.nan for b in bins_comparison]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    width = 0.38
    ax1.bar(indices - width / 2, base_counts, width, label="Baseline count", color="#c62828", alpha=0.8)
    ax1.bar(indices + width / 2, cal_counts, width, label="Calibrated count", color="#1565c0", alpha=0.8)
    ax1.set_ylabel("Sample Count")
    ax1.set_title("Confidence Bin Populations and Observed Accuracy (15 Equal-Width Bins)")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.25)

    ax2.plot(indices, base_accs, "o-", color="#c62828", label="Baseline observed accuracy")
    ax2.plot(indices, cal_accs, "s-", color="#1565c0", label="Calibrated observed accuracy")
    ax2.set_xticks(indices)
    ax2.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_xlabel("Confidence Bin")
    ax2.set_ylabel("Observed Accuracy")
    ax2.legend()
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _validate_pos_probabilities(y_prob_pos: Any, expected_len: int) -> np.ndarray:
    arr = np.asarray(y_prob_pos, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] != expected_len:
        raise ValueError(
            f"y_prob_pos must be 1-dimensional with length {expected_len}, got shape {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise ValueError("y_prob_pos must contain only finite values")
    if (arr < 0.0).any() or (arr > 1.0).any():
        raise ValueError("y_prob_pos values must lie in [0.0, 1.0]")
    return arr.copy()


def compute_threshold_metrics(
    y_true: Any,
    y_prob_pos: Any,
    threshold: float,
) -> dict[str, Any]:
    """Compute binary classification & error-rate metrics at a probability threshold.

    Decision rule: ``y_pred = 1 if y_prob_pos >= threshold else 0``.
    """
    if not np.isfinite(threshold) or not (0.0 <= float(threshold) <= 1.0):
        raise ValueError(f"threshold must be finite and in [0.0, 1.0], got {threshold!r}")

    yt_raw = np.asarray(y_true)
    if yt_raw.ndim != 1 or yt_raw.shape[0] == 0:
        raise ValueError(f"y_true must be a non-empty 1D array, got shape {yt_raw.shape}")
    yt = _validate_binary_targets(yt_raw, expected_len=yt_raw.shape[0])
    yp_pos = _validate_pos_probabilities(y_prob_pos, expected_len=yt.shape[0])

    thr = float(threshold)
    y_pred = (yp_pos >= thr).astype(np.int64)
    cls_metrics = compute_binary_metrics(yt, y_pred, pos_label=POSITIVE_LABEL)
    cm = cls_metrics["confusion_matrix"]
    tn, fp = int(cm[0][0]), int(cm[0][1])
    fn, tp = int(cm[1][0]), int(cm[1][1])

    neg_total = tn + fp
    pos_total = fn + tp
    specificity = float(tn / neg_total) if neg_total > 0 else 0.0
    fpr = float(fp / neg_total) if neg_total > 0 else 0.0
    fnr = float(fn / pos_total) if pos_total > 0 else 0.0

    return {
        "threshold": round(thr, 6),
        "accuracy": float(cls_metrics["accuracy"]),
        "precision": float(cls_metrics["precision"]),
        "recall": float(cls_metrics["recall"]),
        "f1": float(cls_metrics["f1"]),
        "specificity": specificity,
        "fpr": fpr,
        "fnr": fnr,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def sweep_thresholds(
    y_true: Any,
    y_prob_pos: Any,
    start: float = 0.10,
    stop: float = 0.90,
    step: float = 0.01,
) -> list[dict[str, Any]]:
    """Evaluate classification metrics across a grid of probability thresholds."""
    if step <= 0.0 or not (0.0 <= start <= stop <= 1.0):
        raise ValueError(
            f"Invalid threshold grid: start={start}, stop={stop}, step={step}"
        )
    yt_raw = np.asarray(y_true)
    if yt_raw.ndim != 1 or yt_raw.shape[0] == 0:
        raise ValueError(f"y_true must be a non-empty 1D array, got shape {yt_raw.shape}")
    yt = _validate_binary_targets(yt_raw, expected_len=yt_raw.shape[0])
    yp_pos = _validate_pos_probabilities(y_prob_pos, expected_len=yt.shape[0])

    n_steps = int(round((stop - start) / step))
    thresholds = [round(start + i * step, 6) for i in range(n_steps + 1)]
    thresholds = [t for t in thresholds if t <= stop + 1e-9]
    return [compute_threshold_metrics(yt, yp_pos, thr) for thr in thresholds]


def select_optimal_threshold(
    sweep_results: list[dict[str, Any]],
    min_precision: float | None = None,
    min_recall: float | None = None,
) -> dict[str, Any]:
    """Select the F1-optimal threshold with deterministic tie-breaking.

    Tie-breaking order:
        1. Highest ``f1``
        2. Highest ``precision``
        3. Closest ``threshold`` to ``0.50``
        4. Lower ``threshold`` if still tied
    """
    if not sweep_results:
        raise ValueError("sweep_results must not be empty")

    candidates = list(sweep_results)
    if min_precision is not None:
        candidates = [r for r in candidates if r["precision"] >= min_precision]
    if min_recall is not None:
        candidates = [r for r in candidates if r["recall"] >= min_recall]
    if not candidates:
        raise ValueError(
            f"No threshold satisfied constraints (min_precision={min_precision}, min_recall={min_recall})"
        )

    best = max(
        candidates,
        key=lambda r: (
            round(float(r["f1"]), 12),
            round(float(r["precision"]), 12),
            -round(abs(float(r["threshold"]) - 0.50), 12),
            -float(r["threshold"]),
        ),
    )
    return dict(best)


def plot_threshold_vs_f1(
    sweep_results: list[dict[str, Any]],
    default_row: dict[str, Any],
    optimal_row: dict[str, Any],
    output_path: Path | str,
) -> Path:
    """Plot F1-score across thresholds, highlighting default (0.50) and optimal."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    thrs = [r["threshold"] for r in sweep_results]
    f1s = [r["f1"] for r in sweep_results]

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(thrs, f1s, color="#1565c0", linewidth=2, label="Validation F1-score")
    ax.scatter(
        [default_row["threshold"]],
        [default_row["f1"]],
        color="#c62828",
        s=70,
        zorder=5,
        label=f"Default ({default_row['threshold']:.2f}, F1={default_row['f1']:.4f})",
    )
    ax.scatter(
        [optimal_row["threshold"]],
        [optimal_row["f1"]],
        color="#2e7d32",
        marker="*",
        s=150,
        zorder=6,
        label=f"Optimal ({optimal_row['threshold']:.2f}, F1={optimal_row['f1']:.4f})",
    )
    ax.set_title("Validation F1-Score Across Decision Thresholds")
    ax.set_xlabel("Decision Threshold (P(positive) >= threshold)")
    ax.set_ylabel("F1-Score")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_precision_recall_vs_threshold(
    sweep_results: list[dict[str, Any]],
    default_row: dict[str, Any],
    optimal_row: dict[str, Any],
    output_path: Path | str,
) -> Path:
    """Plot precision and recall curves across decision thresholds."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    thrs = [r["threshold"] for r in sweep_results]
    precs = [r["precision"] for r in sweep_results]
    recs = [r["recall"] for r in sweep_results]

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(thrs, precs, color="#1565c0", linewidth=2, label="Precision")
    ax.plot(thrs, recs, color="#ef6c00", linewidth=2, label="Recall")
    ax.axvline(default_row["threshold"], linestyle="--", color="#c62828", alpha=0.75, label=f"Default ({default_row['threshold']:.2f})")
    ax.axvline(optimal_row["threshold"], linestyle=":", color="#2e7d32", linewidth=2, label=f"Optimal ({optimal_row['threshold']:.2f})")
    ax.set_title("Precision and Recall Across Decision Thresholds")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_threshold_vs_accuracy(
    sweep_results: list[dict[str, Any]],
    default_row: dict[str, Any],
    optimal_row: dict[str, Any],
    output_path: Path | str,
) -> Path:
    """Plot accuracy across decision thresholds."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    thrs = [r["threshold"] for r in sweep_results]
    accs = [r["accuracy"] for r in sweep_results]

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(thrs, accs, color="#4527a0", linewidth=2, label="Validation Accuracy")
    ax.scatter(
        [default_row["threshold"]],
        [default_row["accuracy"]],
        color="#c62828",
        s=70,
        zorder=5,
        label=f"Default ({default_row['threshold']:.2f}, Acc={default_row['accuracy']:.4f})",
    )
    ax.scatter(
        [optimal_row["threshold"]],
        [optimal_row["accuracy"]],
        color="#2e7d32",
        marker="*",
        s=150,
        zorder=6,
        label=f"Optimal ({optimal_row['threshold']:.2f}, Acc={optimal_row['accuracy']:.4f})",
    )
    ax.set_title("Validation Accuracy Across Decision Thresholds")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Accuracy")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_threshold_vs_confusion_counts(
    sweep_results: list[dict[str, Any]],
    default_row: dict[str, Any],
    optimal_row: dict[str, Any],
    output_path: Path | str,
) -> Path:
    """Plot False Positives and False Negatives across decision thresholds."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    thrs = [r["threshold"] for r in sweep_results]
    fps = [r["fp"] for r in sweep_results]
    fns = [r["fn"] for r in sweep_results]

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(thrs, fps, color="#c62828", linewidth=2, label="False Positives (FP)")
    ax.plot(thrs, fns, color="#1565c0", linewidth=2, label="False Negatives (FN)")
    ax.axvline(default_row["threshold"], linestyle="--", color="#555555", alpha=0.8, label=f"Default ({default_row['threshold']:.2f})")
    ax.axvline(optimal_row["threshold"], linestyle=":", color="#2e7d32", linewidth=2, label=f"Optimal ({optimal_row['threshold']:.2f})")
    ax.set_title("False Positives and False Negatives Across Decision Thresholds")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Error Count")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_pr_curve_with_thresholds(
    sweep_results: list[dict[str, Any]],
    default_row: dict[str, Any],
    optimal_row: dict[str, Any],
    output_path: Path | str,
) -> Path:
    """Plot Precision-Recall trade-off across swept thresholds with markers."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    recs = [r["recall"] for r in sweep_results]
    precs = [r["precision"] for r in sweep_results]

    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot(recs, precs, color="#1565c0", linewidth=2, label="Threshold sweep (0.10–0.90)")
    ax.scatter(
        [default_row["recall"]],
        [default_row["precision"]],
        color="#c62828",
        s=80,
        zorder=5,
        label=f"Default {default_row['threshold']:.2f} (P={default_row['precision']:.4f}, R={default_row['recall']:.4f})",
    )
    ax.scatter(
        [optimal_row["recall"]],
        [optimal_row["precision"]],
        color="#2e7d32",
        marker="*",
        s=160,
        zorder=6,
        label=f"Optimal {optimal_row['threshold']:.2f} (P={optimal_row['precision']:.4f}, R={optimal_row['recall']:.4f})",
    )
    ax.set_title("Precision–Recall Trade-Off Across Decision Thresholds")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def evaluate_configuration(
    name: str,
    y_true: Any,
    probs: Any,
    threshold: float,
    temperature: float = 1.0,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Evaluate one model configuration, separating thresholded classification from probability calibration."""
    yt_raw = np.asarray(y_true)
    if yt_raw.ndim != 1 or yt_raw.shape[0] == 0:
        raise ValueError(f"y_true must be a non-empty 1D array, got shape {yt_raw.shape}")
    yt = _validate_binary_targets(yt_raw, expected_len=yt_raw.shape[0])
    p = _validate_probabilities(np.asarray(probs, dtype=np.float64))
    if p.shape[0] != yt.shape[0]:
        raise ValueError(f"y_true length {yt.shape[0]} != probs length {p.shape[0]}")

    cls_thr = compute_threshold_metrics(yt, p[:, POSITIVE_LABEL], threshold=threshold)
    cal_m = compute_calibration_metrics(yt, p, n_bins=n_bins, pos_label=POSITIVE_LABEL)
    mean_conf = float(np.mean(np.max(p, axis=1)))

    cm = [[cls_thr["tn"], cls_thr["fp"]], [cls_thr["fn"], cls_thr["tp"]]]
    return {
        "configuration": name,
        "temperature": float(temperature),
        "threshold": float(threshold),
        "samples_evaluated": int(len(yt)),
        "classification_metrics": {
            "accuracy": cls_thr["accuracy"],
            "precision": cls_thr["precision"],
            "recall": cls_thr["recall"],
            "f1": cls_thr["f1"],
            "specificity": cls_thr["specificity"],
            "fpr": cls_thr["fpr"],
            "fnr": cls_thr["fnr"],
            "tn": cls_thr["tn"],
            "fp": cls_thr["fp"],
            "fn": cls_thr["fn"],
            "tp": cls_thr["tp"],
            "confusion_matrix": cm,
        },
        "probability_calibration_metrics": {
            "roc_auc": cal_m["roc_auc"],
            "pr_auc": cal_m["pr_auc"],
            "ece": cal_m["ece"],
            "mce": cal_m["mce"],
            "brier_score": cal_m["brier_score"],
            "log_loss": cal_m["log_loss"],
            "mean_confidence": mean_conf,
            "ece_n_bins": int(n_bins),
        },
    }


def compare_three_configurations(
    y_true: Any,
    baseline_probs: Any,
    calibrated_probs: Any,
    temperature: float,
    optimized_threshold: float,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compare Configurations A (Original), B (Temp-Scaled), and C (Temp-Scaled + Opt Threshold)."""
    cfg_a = evaluate_configuration(
        "Config A: Original BERT (T=1.0, thr=0.50)",
        y_true,
        baseline_probs,
        threshold=0.50,
        temperature=1.0,
        n_bins=n_bins,
    )
    cfg_b = evaluate_configuration(
        f"Config B: Temp-Scaled BERT (T={temperature:.4f}, thr=0.50)",
        y_true,
        calibrated_probs,
        threshold=0.50,
        temperature=temperature,
        n_bins=n_bins,
    )
    cfg_c = evaluate_configuration(
        f"Config C: Temp-Scaled + Opt Thr (T={temperature:.4f}, thr={optimized_threshold:.2f})",
        y_true,
        calibrated_probs,
        threshold=optimized_threshold,
        temperature=temperature,
        n_bins=n_bins,
    )

    configs = [cfg_a, cfg_b, cfg_c]
    flat_rows: list[dict[str, Any]] = []
    for c in configs:
        cm = c["classification_metrics"]
        pm = c["probability_calibration_metrics"]
        flat_rows.append(
            {
                "configuration": c["configuration"],
                "temperature": c["temperature"],
                "threshold": c["threshold"],
                "samples_evaluated": c["samples_evaluated"],
                "accuracy": cm["accuracy"],
                "precision": cm["precision"],
                "recall": cm["recall"],
                "f1": cm["f1"],
                "specificity": cm["specificity"],
                "fpr": cm["fpr"],
                "fnr": cm["fnr"],
                "tn": cm["tn"],
                "fp": cm["fp"],
                "fn": cm["fn"],
                "tp": cm["tp"],
                "roc_auc": pm["roc_auc"],
                "pr_auc": pm["pr_auc"],
                "ece": pm["ece"],
                "mce": pm["mce"],
                "brier_score": pm["brier_score"],
                "log_loss": pm["log_loss"],
                "mean_confidence": pm["mean_confidence"],
            }
        )

    return {
        "samples_evaluated": int(cfg_a["samples_evaluated"]),
        "configurations": configs,
        "summary_table": flat_rows,
    }


def plot_three_config_classification_metrics(
    configs: list[dict[str, Any]],
    output_path: Path | str,
) -> Path:
    """Bar chart comparing Accuracy, Precision, Recall, and F1 across 3 configurations."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    metrics = ["accuracy", "precision", "recall", "f1"]
    labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
    short_names = ["Config A\n(Base 0.50)", "Config B\n(Temp 0.50)", "Config C\n(Temp 0.43)"]
    colors = ["#c62828", "#1565c0", "#2e7d32"]

    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    for i, (cfg, name, color) in enumerate(zip(configs, short_names, colors)):
        vals = [cfg["classification_metrics"][m] for m in metrics]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=name.replace("\n", " "), color=color, alpha=0.85)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.4f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.85, 0.96)
    ax.set_ylabel("Score")
    ax.set_title("Validation Classification Metrics Across Three Configurations")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_three_config_calibration_metrics(
    configs: list[dict[str, Any]],
    output_path: Path | str,
) -> Path:
    """Bar chart comparing ECE, MCE, Brier score, and Log Loss across 3 configurations."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    metrics = ["ece", "mce", "brier_score", "log_loss"]
    labels = ["ECE (15 bins)", "MCE (15 bins)", "Brier Score", "Log Loss"]
    short_names = ["Config A (Base 0.50)", "Config B (Temp 0.50)", "Config C (Temp 0.43)"]
    colors = ["#c62828", "#1565c0", "#2e7d32"]

    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    for i, (cfg, name, color) in enumerate(zip(configs, short_names, colors)):
        vals = [cfg["probability_calibration_metrics"][m] for m in metrics]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=name, color=color, alpha=0.85)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.4f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Error / Loss (lower is better)")
    ax.set_title("Validation Probability Calibration Metrics Across Three Configurations")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_three_config_confusion_matrices(
    configs: list[dict[str, Any]],
    output_path: Path | str,
) -> Path:
    """Side-by-side heatmaps of the three confusion matrices."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    titles = [
        "Config A: Original (thr=0.50)",
        "Config B: Temp-Scaled (thr=0.50)",
        "Config C: Temp-Scaled (thr=0.43)",
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, cfg, title in zip(axes, configs, titles):
        cm = np.asarray(cfg["classification_metrics"]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"])
        ax.set_yticklabels(["True 0", "True 1"])
        thresh = cm.max() / 2.0
        for r in range(2):
            for c in range(2):
                ax.text(
                    c,
                    r,
                    f"{cm[r, c]}",
                    ha="center",
                    va="center",
                    color="white" if cm[r, c] > thresh else "black",
                    fontsize=11,
                    fontweight="bold",
                )
    fig.suptitle("Validation Confusion Matrices Across Three Configurations", y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_three_config_fp_fn(
    configs: list[dict[str, Any]],
    output_path: Path | str,
) -> Path:
    """Bar chart comparing False Positives and False Negatives across 3 configurations."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    short_names = ["Config A\n(Base 0.50)", "Config B\n(Temp 0.50)", "Config C\n(Temp 0.43)"]
    fps = [c["classification_metrics"]["fp"] for c in configs]
    fns = [c["classification_metrics"]["fn"] for c in configs]

    x = np.arange(len(configs))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    b1 = ax.bar(x - width / 2, fps, width, label="False Positives (FP)", color="#c62828", alpha=0.85)
    b2 = ax.bar(x + width / 2, fns, width, label="False Negatives (FN)", color="#1565c0", alpha=0.85)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{int(h)}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(short_names)
    ax.set_ylabel("Validation Error Count")
    ax.set_title("False Positives vs. False Negatives Across Three Configurations")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_three_config_roc_pr(
    y_true: np.ndarray,
    baseline_pos_prob: np.ndarray,
    calibrated_pos_prob: np.ndarray,
    configs: list[dict[str, Any]],
    output_path: Path | str,
) -> Path:
    """Plot ROC and PR curves using continuous probabilities (Config A vs Config B/C)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fpr_a, tpr_a, _ = roc_curve(y_true, baseline_pos_prob)
    fpr_b, tpr_b, _ = roc_curve(y_true, calibrated_pos_prob)
    prec_a, rec_a, _ = precision_recall_curve(y_true, baseline_pos_prob)
    prec_b, rec_b, _ = precision_recall_curve(y_true, calibrated_pos_prob)

    pm_a = configs[0]["probability_calibration_metrics"]
    pm_b = configs[1]["probability_calibration_metrics"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(fpr_a, tpr_a, color="#c62828", linewidth=2, label=f"Config A (AUC={pm_a['roc_auc']:.4f})")
    ax1.plot(fpr_b, tpr_b, "--", color="#1565c0", linewidth=2, label=f"Config B/C (AUC={pm_b['roc_auc']:.4f})")
    ax1.plot([0, 1], [0, 1], ":", color="#555555")
    ax1.set_title("ROC Curve (Continuous Probabilities)")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.legend(loc="lower right")
    ax1.grid(alpha=0.25)

    ax2.plot(rec_a, prec_a, color="#c62828", linewidth=2, label=f"Config A (PR-AUC={pm_a['pr_auc']:.4f})")
    ax2.plot(rec_b, prec_b, "--", color="#1565c0", linewidth=2, label=f"Config B/C (PR-AUC={pm_b['pr_auc']:.4f})")
    ax2.set_title("Precision–Recall Curve (Continuous Probabilities)")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.legend(loc="lower left")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_three_config_confidence_distributions(
    baseline_conf: np.ndarray,
    calibrated_conf: np.ndarray,
    output_path: Path | str,
) -> Path:
    """Compare confidence distributions for Config A vs Config B/C."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    bins = np.linspace(0.5, 1.0, 21)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.hist(
        baseline_conf,
        bins=bins,
        alpha=0.55,
        color="#c62828",
        edgecolor="white",
        label=f"Config A: Original (mean={np.mean(baseline_conf):.4f})",
    )
    ax.hist(
        calibrated_conf,
        bins=bins,
        alpha=0.55,
        color="#1565c0",
        edgecolor="white",
        label=f"Config B/C: Temp-Scaled (mean={np.mean(calibrated_conf):.4f})",
    )
    ax.set_title("Prediction Confidence Distribution: Config A vs. Config B & C")
    ax.set_xlabel("Prediction Confidence (max softmax probability)")
    ax.set_ylabel("Number of Validation Reviews")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
