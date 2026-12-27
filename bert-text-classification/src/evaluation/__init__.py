"""Reusable evaluation utilities for binary sentiment classification."""

from src.evaluation.classification_metrics import (
    compute_binary_metrics,
    evaluate_predictions,
)

__all__ = ["compute_binary_metrics", "evaluate_predictions"]
