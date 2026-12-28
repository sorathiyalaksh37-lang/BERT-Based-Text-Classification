"""Unit tests for calibration metrics, confidence analysis, and plotting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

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
    plot_confidence_distribution,
    plot_confidence_vs_correctness,
    plot_reliability_diagram,
    select_optimal_threshold,
    sweep_thresholds,
)


def test_compute_ece_perfect_and_overconfident() -> None:
    y_true = np.array([0, 1, 0, 1])
    # Perfectly confident & correct -> ECE = 0
    perfect_probs = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ]
    )
    ece, mce, bins = compute_ece(y_true, perfect_probs, n_bins=15)
    assert ece == pytest.approx(0.0, abs=1e-9)
    assert mce == pytest.approx(0.0, abs=1e-9)
    assert len(bins) == 15

    # Overconfident: 90% confident on all 4, but only 2/4 correct -> ECE = |0.5 - 0.9| = 0.4
    overconf_probs = np.array(
        [
            [0.9, 0.1],  # pred 0, true 0 (correct)
            [0.9, 0.1],  # pred 0, true 1 (wrong)
            [0.1, 0.9],  # pred 1, true 0 (wrong)
            [0.1, 0.9],  # pred 1, true 1 (correct)
        ]
    )
    ece2, mce2, _ = compute_ece(y_true, overconf_probs, n_bins=15)
    assert ece2 == pytest.approx(0.4, abs=1e-6)
    assert mce2 == pytest.approx(0.4, abs=1e-6)


def test_compute_ece_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        compute_ece([0, 1], [[0.5, 0.5], [0.5, 0.5]], n_bins=0)
    with pytest.raises(ValueError):
        compute_ece([0, 1], [[0.7, 0.7], [0.5, 0.5]], n_bins=15)
    with pytest.raises(ValueError):
        compute_ece([0, 1], [[np.nan, 0.5], [0.5, 0.5]], n_bins=15)


def test_calibration_metrics_and_confidence_analysis(tmp_path: Path) -> None:
    y_true = np.array([0, 0, 1, 1, 0, 1])
    probs = np.array(
        [
            [0.95, 0.05],  # correct (0.95)
            [0.05, 0.95],  # high-conf error (0.95)
            [0.10, 0.90],  # correct (0.90)
            [0.20, 0.80],  # correct (0.80)
            [0.60, 0.40],  # correct (0.60)
            [0.70, 0.30],  # low-conf error (0.70)
        ]
    )

    metrics = compute_calibration_metrics(y_true, probs, n_bins=15)
    assert metrics["num_samples"] == 6
    assert 0.0 <= metrics["ece"] <= 1.0
    assert metrics["brier_score"] == pytest.approx(compute_brier_score(y_true, probs[:, 1]))
    assert metrics["log_loss"] == pytest.approx(compute_log_loss(y_true, probs[:, 1]))
    assert metrics["pr_auc"] == pytest.approx(compute_pr_auc(y_true, probs[:, 1]))

    conf = analyze_confidence(y_true, probs, high_conf_threshold=0.90)
    assert conf["total_samples"] == 6
    assert conf["correct_predictions"]["count"] == 4
    assert conf["incorrect_predictions"]["count"] == 2
    assert conf["high_confidence_incorrect_count"] == 1
    assert conf["predicted_class_counts"] == {"negative_0": 3, "positive_1": 3}

    is_correct = (np.argmax(probs, axis=1) == y_true).astype(int)
    confs = np.max(probs, axis=1)
    p1 = plot_confidence_distribution(confs, is_correct, tmp_path / "dist.png")
    p2 = plot_reliability_diagram(metrics["ece_bins"], metrics["ece"], tmp_path / "rel.png")
    p3 = plot_confidence_vs_correctness(confs, is_correct, tmp_path / "box.png")
    assert p1.is_file() and p1.stat().st_size > 0
    assert p2.is_file() and p2.stat().st_size > 0
    assert p3.is_file() and p3.stat().st_size > 0


def test_temperature_scaler_fit_transform_and_invariance(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    # Overconfident logits (large magnitude with ~15% label noise) -> T should be > 1.0
    raw = rng.normal(loc=0.0, scale=4.5, size=(200, 2))
    raw_copy = raw.copy()
    labels = (raw[:, 1] > raw[:, 0]).astype(int)
    flip_idx = rng.choice(200, size=30, replace=False)
    labels[flip_idx] = 1 - labels[flip_idx]

    scaler = TemperatureScaler().fit(raw, labels)

    # Input logits untouched
    assert np.array_equal(raw, raw_copy)
    assert scaler.is_fitted
    assert np.isfinite(scaler.temperature) and scaler.temperature > 1.0

    scaled = scaler.transform(raw)
    assert np.allclose(scaled, raw / scaler.temperature)

    probs = scaler.predict_proba(raw)
    assert probs.shape == (200, 2)
    assert np.isfinite(probs).all()
    assert (probs >= 0.0).all() and (probs <= 1.0).all()
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)

    # Predicted classes must be preserved
    assert np.array_equal(np.argmax(raw, axis=1), np.argmax(probs, axis=1))
    assert scaler.optimization_info["nll_after"] <= scaler.optimization_info["nll_before"] + 1e-7

    # Round-trip save/load
    saved = scaler.save(tmp_path / "scaler.json")
    loaded = TemperatureScaler.load(saved)
    assert loaded.temperature == pytest.approx(scaler.temperature)


def test_temperature_scaler_validation_errors() -> None:
    with pytest.raises(ValueError):
        TemperatureScaler(temperature=0.0)
    with pytest.raises(ValueError):
        TemperatureScaler(temperature=-1.5)

    scaler = TemperatureScaler()
    with pytest.raises(ValueError, match="shape"):
        scaler.fit(np.zeros((10, 3)), np.zeros(10, dtype=int))
    with pytest.raises(ValueError, match="finite"):
        scaler.fit(np.array([[np.nan, 0.0], [1.0, 2.0]]), np.array([0, 1]))
    with pytest.raises(ValueError, match="binary"):
        scaler.fit(np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([0, 2]))
    with pytest.raises(ValueError, match="length"):
        scaler.fit(np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([0]))


def test_compare_calibration_and_high_confidence_errors(tmp_path: Path) -> None:
    import pandas as pd
    from src.evaluation.calibration import (
        plot_calibration_error_comparison,
        plot_confidence_bins_comparison,
        plot_confidence_correctness_comparison,
        plot_confidence_distribution_comparison,
        plot_high_confidence_errors_comparison,
        plot_reliability_comparison,
    )

    rng = np.random.default_rng(7)
    raw = rng.normal(loc=0.0, scale=4.0, size=(120, 2))
    labels = (raw[:, 1] > raw[:, 0]).astype(int)
    flip = rng.choice(120, size=15, replace=False)
    labels[flip] = 1 - labels[flip]

    base_scaler = TemperatureScaler(temperature=1.0)
    base_probs = base_scaler.predict_proba(raw)
    cal_scaler = TemperatureScaler().fit(raw, labels)
    cal_probs = cal_scaler.predict_proba(raw)

    comp = compare_calibration(labels, base_probs, cal_probs, n_bins=15)
    assert comp["samples_evaluated"] == 120
    assert comp["predictions_unchanged"] is True
    assert comp["classification_metrics_unchanged"] is True
    assert len(comp["bins_comparison"]) == 15
    assert comp["baseline"]["bin_population"]["empty_bin_count"] >= 0

    hc = analyze_high_confidence_errors(labels, base_probs, thresholds=(0.90, 0.95, 0.99))
    assert set(hc["by_threshold"].keys()) == {"0.90", "0.95", "0.99"}
    assert (
        hc["by_threshold"]["0.90"]["error_count"]
        >= hc["by_threshold"]["0.95"]["error_count"]
        >= hc["by_threshold"]["0.99"]["error_count"]
    )

    bins_csv = tmp_path / "bins.csv"
    pd.DataFrame(comp["bins_comparison"]).to_csv(bins_csv, index=False)
    assert len(pd.read_csv(bins_csv)) == 15

    bm = comp["baseline"]["metrics"]
    cm = comp["calibrated"]["metrics"]
    is_correct = (np.argmax(base_probs, axis=1) == labels).astype(int)
    paths = [
        plot_reliability_comparison(bm["ece_bins"], cm["ece_bins"], bm["ece"], cm["ece"], tmp_path / "1.png"),
        plot_confidence_distribution_comparison(np.max(base_probs, axis=1), np.max(cal_probs, axis=1), tmp_path / "2.png"),
        plot_confidence_correctness_comparison(np.max(base_probs, axis=1), np.max(cal_probs, axis=1), is_correct, tmp_path / "3.png"),
        plot_calibration_error_comparison(bm, cm, tmp_path / "4.png"),
        plot_high_confidence_errors_comparison(comp["baseline"]["high_confidence_errors"], comp["calibrated"]["high_confidence_errors"], tmp_path / "5.png"),
        plot_confidence_bins_comparison(comp["bins_comparison"], tmp_path / "6.png"),
    ]
    assert all(p.is_file() and p.stat().st_size > 0 for p in paths)


def test_threshold_sweep_and_optimal_selection() -> None:
    y_true = np.array([0, 0, 1, 1, 1])
    y_prob = np.array([0.20, 0.45, 0.50, 0.70, 0.85])
    y_true_copy = y_true.copy()
    y_prob_copy = y_prob.copy()

    # Boundary >= check at 0.50 -> preds [0, 0, 1, 1, 1] -> perfect F1=1.0
    m = compute_threshold_metrics(y_true, y_prob, threshold=0.50)
    assert m["accuracy"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(1.0)
    assert m["tp"] == 3 and m["tn"] == 2 and m["fp"] == 0 and m["fn"] == 0

    sweep = sweep_thresholds(y_true, y_prob, start=0.10, stop=0.90, step=0.01)
    assert len(sweep) == 81
    assert np.array_equal(y_true, y_true_copy)
    assert np.array_equal(y_prob, y_prob_copy)

    # Multiple thresholds give F1=1.0 (0.46..0.50); tie-breaker picks precision=1.0 then closest to 0.50 -> 0.50
    best = select_optimal_threshold(sweep)
    assert best["threshold"] == pytest.approx(0.50)

    # Tie-breaker test: equal F1, prefer higher precision, then closer to 0.50
    tied_rows = [
        {"threshold": 0.40, "f1": 0.90, "precision": 0.88, "recall": 0.92},
        {"threshold": 0.45, "f1": 0.90, "precision": 0.91, "recall": 0.89},
        {"threshold": 0.55, "f1": 0.90, "precision": 0.91, "recall": 0.89},
    ]
    # 0.45 and 0.55 are equidistant from 0.50; final deterministic tie-breaker picks 0.45
    assert select_optimal_threshold(tied_rows)["threshold"] == 0.45

    constrained = select_optimal_threshold(sweep, min_precision=0.90, min_recall=0.90)
    assert constrained["precision"] >= 0.90 and constrained["recall"] >= 0.90


def test_threshold_validation_errors() -> None:
    with pytest.raises(ValueError):
        compute_threshold_metrics([0, 1], [0.2, 0.8], threshold=1.1)
    with pytest.raises(ValueError):
        compute_threshold_metrics([0, 1], [0.2, np.nan], threshold=0.5)
    with pytest.raises(ValueError):
        compute_threshold_metrics([0, 2], [0.2, 0.8], threshold=0.5)
    with pytest.raises(ValueError):
        compute_threshold_metrics([0, 1], [0.2], threshold=0.5)


def test_compare_three_configurations_and_charts(tmp_path: Path) -> None:
    from src.evaluation.calibration import (
        plot_three_config_calibration_metrics,
        plot_three_config_classification_metrics,
        plot_three_config_confidence_distributions,
        plot_three_config_confusion_matrices,
        plot_three_config_fp_fn,
        plot_three_config_roc_pr,
    )

    rng = np.random.default_rng(11)
    raw = rng.normal(loc=0.0, scale=3.5, size=(100, 2))
    labels = (raw[:, 1] > raw[:, 0]).astype(int)
    flip = rng.choice(100, size=12, replace=False)
    labels[flip] = 1 - labels[flip]

    base_probs = TemperatureScaler(temperature=1.0).predict_proba(raw)
    cal_scaler = TemperatureScaler().fit(raw, labels)
    cal_probs = cal_scaler.predict_proba(raw)

    base_copy = base_probs.copy()
    cal_copy = cal_probs.copy()

    comp = compare_three_configurations(
        y_true=labels,
        baseline_probs=base_probs,
        calibrated_probs=cal_probs,
        temperature=cal_scaler.temperature,
        optimized_threshold=0.43,
        n_bins=15,
    )
    assert np.array_equal(base_probs, base_copy)
    assert np.array_equal(cal_probs, cal_copy)
    assert comp["samples_evaluated"] == 100
    assert len(comp["configurations"]) == 3

    a, b, c = comp["configurations"]
    # Config A and B share identical thresholded classification metrics
    assert a["classification_metrics"]["confusion_matrix"] == b["classification_metrics"]["confusion_matrix"]
    # Config B and C share identical probability calibration metrics
    assert b["probability_calibration_metrics"]["ece"] == pytest.approx(c["probability_calibration_metrics"]["ece"])
    assert b["probability_calibration_metrics"]["brier_score"] == pytest.approx(
        c["probability_calibration_metrics"]["brier_score"]
    )
    assert b["probability_calibration_metrics"]["roc_auc"] == pytest.approx(
        c["probability_calibration_metrics"]["roc_auc"]
    )

    paths = [
        plot_three_config_classification_metrics(comp["configurations"], tmp_path / "1.png"),
        plot_three_config_calibration_metrics(comp["configurations"], tmp_path / "2.png"),
        plot_three_config_confusion_matrices(comp["configurations"], tmp_path / "3.png"),
        plot_three_config_fp_fn(comp["configurations"], tmp_path / "4.png"),
        plot_three_config_roc_pr(labels, base_probs[:, 1], cal_probs[:, 1], comp["configurations"], tmp_path / "5.png"),
        plot_three_config_confidence_distributions(np.max(base_probs, axis=1), np.max(cal_probs, axis=1), tmp_path / "6.png"),
    ]
    assert all(p.is_file() and p.stat().st_size > 0 for p in paths) > 0
