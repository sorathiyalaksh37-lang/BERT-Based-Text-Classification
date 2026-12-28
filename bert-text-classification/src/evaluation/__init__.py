"""Reusable evaluation utilities for binary sentiment classification."""

from src.evaluation.calibration import (
    TemperatureScaler,
    analyze_confidence,
    analyze_high_confidence_errors,
    compare_calibration,
    compare_three_configurations,
    compute_brier_score,
    compute_calibration_metrics,
    compute_ece,
    compute_log_loss,
    compute_pr_auc,
    compute_threshold_metrics,
    evaluate_configuration,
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
    "compare_three_configurations",
    "compute_binary_metrics",
    "compute_brier_score",
    "compute_calibration_metrics",
    "compute_ece",
    "compute_log_loss",
    "compute_pr_auc",
    "compute_threshold_metrics",
    "evaluate_configuration",
    "evaluate_predictions",
    "select_optimal_threshold",
    "sweep_thresholds",
]
