"""Phase 8 – Step 8.5: Threshold Optimization on Temperature-Scaled Probabilities.

Loads the saved Step 8.3 calibrated validation predictions (`4,956` samples),
sweeps thresholds from `0.10` to `0.90` in steps of `0.01`, selects the
F1-optimal threshold with deterministic tie-breaking, and saves sweep results,
selected threshold metadata, a Markdown report, and 5 diagnostic charts.

Never retrains BERT, modifies the checkpoint, refits temperature, or accesses
the official IMDb test dataset.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config.settings import EXPERIMENTS_DIR, REPORTS_DIR
from src.evaluation.calibration import (
    plot_pr_curve_with_thresholds,
    plot_precision_recall_vs_threshold,
    plot_threshold_vs_accuracy,
    plot_threshold_vs_confusion_counts,
    plot_threshold_vs_f1,
    select_optimal_threshold,
    sweep_thresholds,
)

TEMP_SCALING_DIR: Path = EXPERIMENTS_DIR / "bert" / "phase8_calibration" / "temperature_scaling"
THRESHOLD_OUTPUT_DIR: Path = EXPERIMENTS_DIR / "bert" / "phase8_calibration" / "threshold_optimization"
THRESHOLD_FIGURES_DIR: Path = REPORTS_DIR / "figures" / "phase8" / "step8_5_threshold_optimization"
EXPECTED_SAMPLES: int = 4956


def _build_report_md(
    default_row: dict[str, Any],
    optimal_row: dict[str, Any],
    prec90_thresholds: list[float],
    rec90_thresholds: list[float],
    sweep_rows: list[dict[str, Any]],
    figures_dir: Path,
) -> str:
    prec_range = (
        f"`{prec90_thresholds[0]:.2f}` to `{prec90_thresholds[-1]:.2f}` ({len(prec90_thresholds)} thresholds)"
        if prec90_thresholds
        else "None"
    )
    rec_range = (
        f"`{rec90_thresholds[0]:.2f}` to `{rec90_thresholds[-1]:.2f}` ({len(rec90_thresholds)} thresholds)"
        if rec90_thresholds
        else "None"
    )

    lines = [
        "# Phase 8 – Step 8.5: Threshold Optimization Report",
        "",
        "## 1. Methodology",
        f"- **Dataset**: Temperature-scaled IMDb validation predictions (`{EXPECTED_SAMPLES:,}` samples; official test set untouched).",
        "- **Decision rule**: `predicted_sentiment = 1 if calibrated_positive_probability >= threshold else 0`.",
        f"- **Sweep grid**: `0.10` to `0.90` inclusive, step `0.01` (`{len(sweep_rows)}` thresholds).",
        "- **Selection criterion**: Maximum validation F1-score; tie-breakers: (1) higher precision, (2) closest to `0.50`.",
        "",
        "## 2. Default vs. F1-Optimal Threshold Comparison",
        "",
        "| Metric | Default (`0.50`) | F1-Optimal (`{:.2f}`) | Delta |".format(optimal_row["threshold"]),
        "|---|---:|---:|---:|",
        f"| Accuracy | {default_row['accuracy']:.6f} | {optimal_row['accuracy']:.6f} | {optimal_row['accuracy'] - default_row['accuracy']:+.6f} |",
        f"| Precision | {default_row['precision']:.6f} | {optimal_row['precision']:.6f} | {optimal_row['precision'] - default_row['precision']:+.6f} |",
        f"| Recall | {default_row['recall']:.6f} | {optimal_row['recall']:.6f} | {optimal_row['recall'] - default_row['recall']:+.6f} |",
        f"| F1-score | {default_row['f1']:.6f} | {optimal_row['f1']:.6f} | {optimal_row['f1'] - default_row['f1']:+.6f} |",
        f"| Specificity | {default_row['specificity']:.6f} | {optimal_row['specificity']:.6f} | {optimal_row['specificity'] - default_row['specificity']:+.6f} |",
        f"| FPR | {default_row['fpr']:.6f} | {optimal_row['fpr']:.6f} | {optimal_row['fpr'] - default_row['fpr']:+.6f} |",
        f"| FNR | {default_row['fnr']:.6f} | {optimal_row['fnr']:.6f} | {optimal_row['fnr'] - default_row['fnr']:+.6f} |",
        "",
        "## 3. Confusion Matrix Comparison",
        f"- **Default (`0.50`)**: `TN={default_row['tn']}, FP={default_row['fp']}, FN={default_row['fn']}, TP={default_row['tp']}`",
        f"- **F1-Optimal (`{optimal_row['threshold']:.2f}`)**: `TN={optimal_row['tn']}, FP={optimal_row['fp']}, FN={optimal_row['fn']}, TP={optimal_row['tp']}`",
        "",
        "## 4. Precision–Recall Trade-Off & Constraint Regions",
        f"- **Thresholds achieving `precision >= 0.90`**: {prec_range}",
        f"- **Thresholds achieving `recall >= 0.90`**: {rec_range}",
        f"- **Reason for selecting `{optimal_row['threshold']:.2f}`**: Achieved the highest validation F1-score (`{optimal_row['f1']:.6f}`) across `[0.10, 0.90]` under the defined tie-breaking rules.",
        "",
        "## 5. Limitations & Validation-Only Status",
        "- This threshold was selected solely on the `4,956`-sample IMDb validation split. Generalization of the selected threshold cannot be claimed until evaluated independently on the held-out test set in a later approved step.",
        f"- Charts saved under `{figures_dir}`.",
        "",
    ]
    return "\n".join(lines)


def run_threshold_optimization(
    temp_scaling_dir: Path = TEMP_SCALING_DIR,
    output_dir: Path = THRESHOLD_OUTPUT_DIR,
    figures_dir: Path = THRESHOLD_FIGURES_DIR,
) -> dict[str, Any]:
    """Run threshold sweep [0.10, 0.90] on calibrated validation probabilities."""
    cal_csv = temp_scaling_dir / "calibrated_validation_predictions.csv"
    if not cal_csv.is_file():
        raise FileNotFoundError(f"Missing calibrated predictions CSV: {cal_csv}")

    df = pd.read_csv(cal_csv)
    if len(df) != EXPECTED_SAMPLES:
        raise ValueError(f"Expected {EXPECTED_SAMPLES} rows, got {len(df)}")

    y_true = df["actual_sentiment"].to_numpy(dtype=np.int64)
    y_prob_pos = df["calibrated_positive_probability"].to_numpy(dtype=np.float64)

    sweep_rows = sweep_thresholds(y_true, y_prob_pos, start=0.10, stop=0.90, step=0.01)
    default_matches = [r for r in sweep_rows if abs(r["threshold"] - 0.50) < 1e-6]
    if len(default_matches) != 1:
        raise RuntimeError("Default threshold 0.50 missing from sweep")
    default_row = default_matches[0]
    optimal_row = select_optimal_threshold(sweep_rows)

    prec90_thresholds = [r["threshold"] for r in sweep_rows if r["precision"] >= 0.90]
    rec90_thresholds = [r["threshold"] for r in sweep_rows if r["recall"] >= 0.90]

    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    sweep_csv_path = output_dir / "threshold_sweep.csv"
    pd.DataFrame(sweep_rows).to_csv(sweep_csv_path, index=False)

    selected_payload = {
        "selected_threshold": optimal_row["threshold"],
        "selection_criterion": "max_validation_f1_with_precision_then_closeness_to_0.50_tiebreak",
        "validation_only": True,
        "default_threshold_metrics": default_row,
        "selected_threshold_metrics": optimal_row,
    }
    selected_json_path = output_dir / "selected_threshold.json"
    selected_json_path.write_text(json.dumps(selected_payload, indent=2), encoding="utf-8")

    results_payload = {
        "step": "Phase 8 - Step 8.5: Threshold Optimization",
        "samples_evaluated": int(EXPECTED_SAMPLES),
        "sweep_count": len(sweep_rows),
        "default_threshold": default_row,
        "optimal_threshold": optimal_row,
        "thresholds_precision_ge_0_90": prec90_thresholds,
        "thresholds_recall_ge_0_90": rec90_thresholds,
        "validation_only_warning": "Selected on validation data only; not yet independently tested.",
    }
    results_json_path = output_dir / "threshold_optimization_results.json"
    results_json_path.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")

    report_md_path = output_dir / "threshold_optimization_report.md"
    report_md_path.write_text(
        _build_report_md(
            default_row,
            optimal_row,
            prec90_thresholds,
            rec90_thresholds,
            sweep_rows,
            figures_dir,
        ),
        encoding="utf-8",
    )

    figs = [
        plot_threshold_vs_f1(sweep_rows, default_row, optimal_row, figures_dir / "01_threshold_vs_f1.png"),
        plot_precision_recall_vs_threshold(
            sweep_rows, default_row, optimal_row, figures_dir / "02_precision_recall_vs_threshold.png"
        ),
        plot_threshold_vs_accuracy(
            sweep_rows, default_row, optimal_row, figures_dir / "03_threshold_vs_accuracy.png"
        ),
        plot_threshold_vs_confusion_counts(
            sweep_rows, default_row, optimal_row, figures_dir / "04_threshold_vs_confusion_counts.png"
        ),
        plot_pr_curve_with_thresholds(
            sweep_rows, default_row, optimal_row, figures_dir / "05_precision_recall_curve_thresholds.png"
        ),
    ]

    return {
        "default": default_row,
        "optimal": optimal_row,
        "prec90_count": len(prec90_thresholds),
        "rec90_count": len(rec90_thresholds),
        "outputs": {
            "sweep_csv": str(sweep_csv_path),
            "results_json": str(results_json_path),
            "selected_json": str(selected_json_path),
            "report_md": str(report_md_path),
            "figures": [str(f) for f in figs],
        },
    }


if __name__ == "__main__":
    res = run_threshold_optimization()
    d, o = res["default"], res["optimal"]
    print(f"Default (0.50): Acc={d['accuracy']:.6f} | Prec={d['precision']:.6f} | Rec={d['recall']:.6f} | F1={d['f1']:.6f}")
    print(f"Optimal ({o['threshold']:.2f}): Acc={o['accuracy']:.6f} | Prec={o['precision']:.6f} | Rec={o['recall']:.6f} | F1={o['f1']:.6f}")
    print(f"P>=0.90 thresholds: {res['prec90_count']} | R>=0.90 thresholds: {res['rec90_count']}")
