"""Reusable evaluation utilities for binary sentiment classification."""

from src.evaluation.calibration import (
    TemperatureScaler,
    analyze_confidence,
    analyze_high_confidence_errors,
    compare_calibration,
    compute_brier_score,
    compute_calibration_metrics,
    compute_ece,
    compute_log_loss,
    compute_pr_auc,
    compute_threshold_metrics,
    select_optimal_threshold,
    sweep_thresholds,
)
from src.evaluation.classification_metrics import (
    compute_binary_metrics,
    evaluate_predictions,
)

__all__ = [
    "TemperatureScaler",
    "analyze_confidence",
    "analyze_high_confidence_errors",
    "compare_calibration",
    "compute_binary_metrics",
    "compute_brier_score",
    "compute_calibration_metrics",
    "compute_ece",
    "compute_log_loss",
    "compute_pr_auc",
    "compute_threshold_metrics",
    "evaluate_predictions",
    "select_optimal_threshold",
    "sweep_thresholds",
]
