"""Phase 8 – Step 8.3: Temperature Scaling Calibration on Saved Validation Logits.

Loads the saved Step 8.2 validation logits and predictions (no BERT inference,
no checkpoint modification, no test dataset access), fits a scalar temperature
``T > 0`` by minimizing validation NLL, and saves calibrated outputs and
before/after calibration metrics.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config.settings import EXPERIMENTS_DIR
from src.evaluation.calibration import (
    TemperatureScaler,
    analyze_confidence,
    compute_calibration_metrics,
)

BASELINE_DIR: Path = EXPERIMENTS_DIR / "bert" / "phase8_calibration" / "baseline"
TEMP_SCALING_DIR: Path = EXPERIMENTS_DIR / "bert" / "phase8_calibration" / "temperature_scaling"
EXPECTED_SAMPLES: int = 4956


def run_temperature_scaling(
    baseline_dir: Path = BASELINE_DIR,
    output_dir: Path = TEMP_SCALING_DIR,
) -> dict[str, Any]:
    """Fit TemperatureScaler on saved validation logits and save calibrated outputs."""
    npz_path = baseline_dir / "baseline_validation_logits.npz"
    csv_path = baseline_dir / "baseline_validation_predictions.csv"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing baseline logits file: {npz_path}")
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing baseline predictions CSV: {csv_path}")

    npz = np.load(npz_path)
    raw_logits = np.asarray(npz["logits"], dtype=np.float64)
    npz_labels = np.asarray(npz["labels"], dtype=np.int64)
    npz_preds = np.asarray(npz["predictions"], dtype=np.int64)
    baseline_probs = np.asarray(npz["probabilities"], dtype=np.float64)

    baseline_df = pd.read_csv(csv_path)
    if len(baseline_df) != EXPECTED_SAMPLES or raw_logits.shape != (EXPECTED_SAMPLES, 2):
        raise ValueError(
            f"Expected {EXPECTED_SAMPLES} samples and logits shape ({EXPECTED_SAMPLES}, 2), "
            f"got csv={len(baseline_df)}, logits={raw_logits.shape}"
        )
    if not np.isfinite(raw_logits).all():
        raise ValueError("Non-finite values found in baseline raw logits")

    csv_labels = baseline_df["actual_sentiment"].to_numpy(dtype=np.int64)
    csv_preds = baseline_df["predicted_sentiment"].to_numpy(dtype=np.int64)
    if not np.array_equal(npz_labels, csv_labels):
        raise ValueError("Label mismatch / row order mismatch between NPZ and CSV")
    if not np.array_equal(npz_preds, csv_preds):
        raise ValueError("Prediction mismatch between NPZ and CSV")
    if not set(csv_labels.tolist()).issubset({0, 1}):
        raise ValueError("Labels must be strictly binary {0, 1}")

    # Fit scalar temperature T > 0 on raw validation logits (without modifying raw_logits)
    raw_logits_snapshot = raw_logits.copy()
    scaler = TemperatureScaler().fit(raw_logits, csv_labels)
    assert np.array_equal(raw_logits, raw_logits_snapshot), "Input logits were unexpectedly mutated"

    scaled_logits = scaler.transform(raw_logits)
    calibrated_probs = scaler.predict_proba(raw_logits)
    calibrated_preds = np.argmax(calibrated_probs, axis=1)
    calibrated_conf = np.max(calibrated_probs, axis=1)
    calibrated_correct = (calibrated_preds == csv_labels).astype(np.int64)

    # Strict calibration & invariance verifications
    if not np.isfinite(scaler.temperature) or scaler.temperature <= 0.0:
        raise ValueError(f"Invalid learned temperature: {scaler.temperature}")
    if not np.isfinite(calibrated_probs).all():
        raise ValueError("Calibrated probabilities contain non-finite values")
    if (calibrated_probs < 0.0).any() or (calibrated_probs > 1.0).any():
        raise ValueError("Calibrated probabilities outside [0, 1]")
    if not np.allclose(calibrated_probs.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("Calibrated probability rows do not sum to 1.0")
    if not np.array_equal(calibrated_preds, csv_preds):
        raise ValueError("Positive scalar temperature scaling unexpectedly changed predicted classes")

    baseline_metrics = compute_calibration_metrics(csv_labels, baseline_probs, n_bins=15)
    calibrated_metrics = compute_calibration_metrics(csv_labels, calibrated_probs, n_bins=15)
    baseline_conf_analysis = analyze_confidence(csv_labels, baseline_probs, high_conf_threshold=0.90)
    calibrated_conf_analysis = analyze_confidence(csv_labels, calibrated_probs, high_conf_threshold=0.90)

    nll_before = float(scaler.optimization_info["nll_before"])
    nll_after = float(scaler.optimization_info["nll_after"])
    if nll_after > nll_before + 1e-7:
        raise ValueError(f"NLL worsened after temperature scaling: {nll_before} -> {nll_after}")

    output_dir.mkdir(parents=True, exist_ok=True)
    scaler_path = scaler.save(output_dir / "temperature_scaler.json")

    cal_df = pd.DataFrame(
        {
            "actual_sentiment": csv_labels,
            "predicted_sentiment": calibrated_preds,
            "negative_logit": scaled_logits[:, 0],
            "positive_logit": scaled_logits[:, 1],
            "calibrated_negative_probability": calibrated_probs[:, 0],
            "calibrated_positive_probability": calibrated_probs[:, 1],
            "confidence": calibrated_conf,
            "correct": calibrated_correct,
        }
    )
    cal_csv_path = output_dir / "calibrated_validation_predictions.csv"
    cal_df.to_csv(cal_csv_path, index=False)

    cal_npz_path = output_dir / "calibrated_validation_logits.npz"
    np.savez_compressed(
        cal_npz_path,
        raw_logits=raw_logits,
        scaled_logits=scaled_logits,
        temperature=np.array([scaler.temperature], dtype=np.float64),
        calibrated_probabilities=calibrated_probs,
        predictions=calibrated_preds,
        labels=csv_labels,
        confidence=calibrated_conf,
        correct=calibrated_correct,
    )

    metrics_payload: dict[str, Any] = {
        "step": "Phase 8 - Step 8.3: Temperature Scaling",
        "samples_evaluated": int(EXPECTED_SAMPLES),
        "learned_temperature": float(scaler.temperature),
        "optimization": scaler.optimization_info,
        "verifications": {
            "temperature_finite_and_positive": True,
            "calibrated_probs_finite_and_in_unit_interval": True,
            "calibrated_probs_sum_to_one": True,
            "predicted_classes_unchanged": True,
            "classification_metrics_unchanged": bool(
                np.isclose(baseline_metrics["accuracy"], calibrated_metrics["accuracy"])
                and np.isclose(baseline_metrics["f1"], calibrated_metrics["f1"])
            ),
            "nll_non_regression": bool(nll_after <= nll_before + 1e-7),
        },
        "before_calibration": baseline_metrics,
        "after_calibration": calibrated_metrics,
        "confidence_analysis_before": baseline_conf_analysis,
        "confidence_analysis_after": calibrated_conf_analysis,
    }
    metrics_json_path = output_dir / "temperature_scaling_metrics.json"
    metrics_json_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    return {
        "temperature": float(scaler.temperature),
        "nll_before": nll_before,
        "nll_after": nll_after,
        "before": baseline_metrics,
        "after": calibrated_metrics,
        "outputs": {
            "scaler_json": str(scaler_path),
            "predictions_csv": str(cal_csv_path),
            "logits_npz": str(cal_npz_path),
            "metrics_json": str(metrics_json_path),
        },
    }


if __name__ == "__main__":
    res = run_temperature_scaling()
    b, a = res["before"], res["after"]
    print(f"Learned Temperature T = {res['temperature']:.6f}")
    print(f"NLL:   {res['nll_before']:.6f} -> {res['nll_after']:.6f}")
    print(f"ECE:   {b['ece']:.6f} -> {a['ece']:.6f}")
    print(f"Brier: {b['brier_score']:.6f} -> {a['brier_score']:.6f}")
    print(f"Acc:   {b['accuracy']:.6f} -> {a['accuracy']:.6f} | F1: {b['f1']:.6f} -> {a['f1']:.6f}")
