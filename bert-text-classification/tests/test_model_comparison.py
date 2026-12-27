"""Unit tests for traditional ML comparison, error analysis, and McNemar's test."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.model_comparison import (
    DEFAULT_COMPARISON_CSV,
    DEFAULT_ERROR_PARQUET,
    apply_holm_bonferroni,
    build_error_analysis_frame,
    mcnemar_test,
)


def test_mcnemar_exact_binomial() -> None:
    # b=6, c=0 -> discordant < 25 triggers exact binomial
    y_true = np.array([1] * 10)
    pred_a = np.array([1] * 10)
    pred_b = np.array([1] * 4 + [0] * 6)
    res = mcnemar_test(y_true, pred_a, pred_b)
    assert res["method"] == "exact_binomial"
    assert res["a_correct_b_wrong"] == 6
    assert res["a_wrong_b_correct"] == 0
    assert res["p_value"] == pytest.approx(2 * (0.5 ** 6))


def test_mcnemar_chi2_continuity_corrected() -> None:
    y_true = np.array([1] * 80)
    pred_a = np.array([1] * 70 + [0] * 10)
    pred_b = np.array([1] * 40 + [0] * 40)
    res = mcnemar_test(y_true, pred_a, pred_b)
    assert res["method"] == "chi2_continuity_corrected"
    assert res["discordant_total"] == 30
    assert 0.0 <= res["p_value"] <= 1.0


def test_mcnemar_degenerate_identical() -> None:
    y = np.array([0, 1, 0, 1])
    res = mcnemar_test(y, y, y)
    assert res["discordant_total"] == 0
    assert res["p_value"] == 1.0


def test_holm_bonferroni_correction() -> None:
    raw = [0.001, 0.04, 0.03]
    adj = apply_holm_bonferroni(raw)
    assert adj[0] == pytest.approx(0.003)
    assert adj[2] == pytest.approx(0.06)
    assert adj[1] == pytest.approx(0.06)


def test_build_error_analysis_frame_categories() -> None:
    val_df = pd.DataFrame(
        {
            "file_path": ["f0", "f1", "f2", "f3"],
            "review": ["r0", "r1 two", "r2 three words", "r3 four total words"],
            "sentiment": [1, 0, 1, 0],
        }
    )
    preds = {
        "lr": np.array([1, 0, 1, 1]),   # wrong on f3
        "nb": np.array([1, 1, 0, 1]),   # wrong on f1, f2, f3
        "svm": np.array([1, 0, 0, 1]),  # wrong on f2, f3
    }
    scores = {
        "lr": np.array([0.9, 0.1, 0.8, 0.7]),
        "nb": np.array([0.85, 0.6, 0.4, 0.75]),
        "svm": np.array([1.5, -1.2, -0.3, 0.9]),
    }
    err_df = build_error_analysis_frame(val_df, preds, scores)
    assert list(err_df["n_models_wrong"]) == [0, 1, 2, 3]
    assert list(err_df["error_category"]) == [
        "all_correct",
        "single_model_error",
        "two_model_error",
        "all_three_wrong",
    ]
    assert list(err_df["word_count"]) == [1, 2, 3, 4]
