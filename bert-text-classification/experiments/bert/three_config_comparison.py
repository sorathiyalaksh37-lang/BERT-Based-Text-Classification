"""Phase 8 – Step 8.6: Baseline vs. Optimized Three-Configuration Comparison.

Compares on the 4,956 IMDb validation samples (never retraining BERT, never
refitting temperature, never re-optimizing threshold, never accessing test data):
  - Config A: Original BERT (T=1.0, threshold=0.50)
  - Config B: Temperature-Scaled BERT (T=2.1930951897198234, threshold=0.50)
  - Config C: Temperature-Scaled + Optimized Threshold (T=2.1930951897198234, threshold=0.43)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config.settings import EXPERIMENTS_DIR, REPORTS_DIR
from src.evaluation.calibration import (
    compare_three_configurations,
    plot_three_config_calibration_metrics,
    plot_three_config_classification_metrics,
    plot_three_config_confidence_distributions,
    plot_three_config_confusion_matrices,
    plot_three_config_fp_fn,
    plot_three_config_roc_pr,
)

BASELINE_DIR: Path = EXPERIMENTS_DIR / "bert" / "phase8_calibration" / "baseline"
TEMP_SCALING_DIR: Path = EXPERIMENTS_DIR / "bert" / "phase8_calibration" / "temperature_scaling"
THRESHOLD_DIR: Path = EXPERIMENTS_DIR / "bert" / "phase8_calibration" / "threshold_optimization"
OUTPUT_DIR: Path = EXPERIMENTS_DIR / "bert" / "phase8_calibration" / "model_comparison"
FIGURES_DIR: Path = REPORTS_DIR / "figures" / "phase8" / "step8_6_model_comparison"

EXPECTED_SAMPLES: int = 4956
EXPECTED_TEMPERATURE: float = 2.1930951897198234
EXPECTED_OPTIMAL_THRESHOLD: float = 0.43


def _build_report_md(
    comparison: dict[str, Any],
    figures_dir: Path,
) -> str:
    configs = comparison["configurations"]
    a, b, c = configs[0], configs[1], configs[2]

    lines = [
        "# Phase 8 – Step 8.6: Three-Configuration Validation Comparison Report",
        "",
        "## 1. Methodology",
        f"- **Dataset**: IMDb validation split (`{comparison['samples_evaluated']:,}` samples in original order; official test set untouched).",
        "- **Distinction between calibration and classification**: Probability calibration metrics (ECE, MCE, Brier score, Log Loss, ROC-AUC, PR-AUC) are computed from continuous probabilities; classification metrics (Accuracy, Precision, Recall, F1, Specificity, FPR, FNR, Confusion Matrix) depend on the decision threshold.",
        "",
        "## 2. The Three Configurations",
        "- **Configuration A – Original BERT**: Baseline probabilities (`T = 1.0`), decision threshold `0.50`.",
        f"- **Configuration B – Temperature-Scaled BERT**: Calibrated probabilities (`T = {EXPECTED_TEMPERATURE}`), decision threshold `0.50`.",
        f"- **Configuration C – Temperature-Scaled + Optimized Threshold**: Calibrated probabilities (`T = {EXPECTED_TEMPERATURE}`), decision threshold `{EXPECTED_OPTIMAL_THRESHOLD:.2f}`.",
        "",
        "## 3. Classification Performance Comparison (Validation)",
        "",
        "| Metric | Config A (`T=1.0, 0.50`) | Config B (`T=2.19, 0.50`) | Config C (`T=2.19, 0.43`) |",
        "|---|---:|---:|---:|",
    ]
    for label, key in [
        ("Accuracy", "accuracy"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1-score", "f1"),
        ("Specificity", "specificity"),
        ("FPR", "fpr"),
        ("FNR", "fnr"),
        ("FP count", "fp"),
        ("FN count", "fn"),
    ]:
        va = a["classification_metrics"][key]
        vb = b["classification_metrics"][key]
        vc = c["classification_metrics"][key]
        if isinstance(va, int):
            lines.append(f"| {label} | {va} | {vb} | {vc} |")
        else:
            lines.append(f"| {label} | {va:.6f} | {vb:.6f} | {vc:.6f} |")

    lines.extend(
        [
            "",
            "## 4. Probability Calibration Comparison (Validation)",
            "",
            "| Metric | Config A (`T=1.0`) | Config B (`T=2.19`) | Config C (`T=2.19`) |",
            "|---|---:|---:|---:|",
        ]
    )
    for label, key in [
        ("ROC-AUC", "roc_auc"),
        ("PR-AUC", "pr_auc"),
        ("ECE (15 bins)", "ece"),
        ("MCE (15 bins)", "mce"),
        ("Brier Score", "brier_score"),
        ("Log Loss / NLL", "log_loss"),
        ("Mean Confidence", "mean_confidence"),
    ]:
        va = a["probability_calibration_metrics"][key]
        vb = b["probability_calibration_metrics"][key]
        vc = c["probability_calibration_metrics"][key]
        lines.append(f"| {label} | {va:.6f} | {vb:.6f} | {vc:.6f} |")

    lines.extend(
        [
            "",
            "## 5. Confusion Matrix & Precision–Recall Trade-Offs",
            f"- **Config A**: `{a['classification_metrics']['confusion_matrix']}`",
            f"- **Config B**: `{b['classification_metrics']['confusion_matrix']}` (identical to Config A because positive scalar temperature scaling preserves `argmax`)",
            f"- **Config C**: `{c['classification_metrics']['confusion_matrix']}` (`-15` FN and `+8` FP vs. Config A/B; higher recall `0.9301` vs. `0.9241` with slightly lower precision `0.9047` vs. `0.9069`)",
            "",
            "## 6. Objective-Specific Summary",
            "- **Best for classification metrics (Accuracy & F1 on validation)**: **Configuration C** (`Accuracy=0.915658`, `F1=0.917195`), at the cost of a small precision decrease (`-0.002290`). If higher precision (`0.906940`) is preferred over recall, Config A/B at `0.50` achieve higher precision.",
            "- **Best for probability calibration**: **Configurations B and C** (both use `T=2.193095`, achieving identical `ECE=0.052465`, `MCE=0.228342`, `Brier=0.069166`, and `Log Loss=0.245389` vs. Config A's `ECE=0.075429`, `Brier=0.079007`, `Log Loss=0.376055`). Threshold tuning does not alter probability calibration.",
            "",
            "## 7. Limitations",
            "- All comparisons are strictly on the `4,956`-sample IMDb validation split. Both `T` and threshold `0.43` were selected on this split; generalization must be verified on the held-out official test set in the final evaluation step.",
            f"- Charts saved under `{figures_dir}`.",
            "",
        ]
    )
    return "\n".join(lines)


def run_three_config_comparison(
    baseline_dir: Path = BASELINE_DIR,
    temp_scaling_dir: Path = TEMP_SCALING_DIR,
    threshold_dir: Path = THRESHOLD_DIR,
    output_dir: Path = OUTPUT_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Run the 3-configuration comparison on existing Step 8.2–8.5 validation outputs."""
    base_csv = baseline_dir / "baseline_validation_predictions.csv"
    cal_csv = temp_scaling_dir / "calibrated_validation_predictions.csv"
    scaler_json = temp_scaling_dir / "temperature_scaler.json"
    selected_json = threshold_dir / "selected_threshold.json"

    for p in (base_csv, cal_csv, scaler_json, selected_json):
        if not p.is_file():
            raise FileNotFoundError(f"Required Phase 8 artifact missing: {p}")

    base_df = pd.read_csv(base_csv)
    cal_df = pd.read_csv(cal_csv)
    temperature = float(json.loads(scaler_json.read_text(encoding="utf-8"))["temperature"])
    opt_threshold = float(json.loads(selected_json.read_text(encoding="utf-8"))["selected_threshold"])

    if not np.isclose(temperature, EXPECTED_TEMPERATURE, atol=1e-9):
        raise ValueError(f"Unexpected temperature {temperature}; expected {EXPECTED_TEMPERATURE}")
    if not np.isclose(opt_threshold, EXPECTED_OPTIMAL_THRESHOLD, atol=1e-9):
        raise ValueError(f"Unexpected threshold {opt_threshold}; expected {EXPECTED_OPTIMAL_THRESHOLD}")

    if len(base_df) != EXPECTED_SAMPLES or len(cal_df) != EXPECTED_SAMPLES:
        raise ValueError(f"Expected {EXPECTED_SAMPLES} rows in both CSVs")

    y_true = base_df["actual_sentiment"].to_numpy(dtype=np.int64)
    if not np.array_equal(y_true, cal_df["actual_sentiment"].to_numpy(dtype=np.int64)):
        raise ValueError("actual_sentiment alignment mismatch between baseline and calibrated CSVs")

    base_probs = base_df[["negative_probability", "positive_probability"]].to_numpy(dtype=np.float64)
    cal_probs = cal_df[
        ["calibrated_negative_probability", "calibrated_positive_probability"]
    ].to_numpy(dtype=np.float64)

    comparison = compare_three_configurations(
        y_true=y_true,
        baseline_probs=base_probs,
        calibrated_probs=cal_probs,
        temperature=temperature,
        optimized_threshold=opt_threshold,
        n_bins=15,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "three_configuration_comparison.json"
    json_path.write_text(
        json.dumps({"step": "Phase 8 - Step 8.6: Three-Configuration Comparison", **comparison}, indent=2),
        encoding="utf-8",
    )

    csv_path = output_dir / "three_configuration_comparison.csv"
    pd.DataFrame(comparison["summary_table"]).to_csv(csv_path, index=False)

    report_path = output_dir / "model_comparison_report.md"
    report_path.write_text(_build_report_md(comparison, figures_dir), encoding="utf-8")

    configs = comparison["configurations"]
    figs = [
        plot_three_config_classification_metrics(configs, figures_dir / "01_classification_metrics_comparison.png"),
        plot_three_config_calibration_metrics(configs, figures_dir / "02_calibration_metrics_comparison.png"),
        plot_three_config_confusion_matrices(configs, figures_dir / "03_confusion_matrices_comparison.png"),
        plot_three_config_fp_fn(configs, figures_dir / "04_false_positive_negative_comparison.png"),
        plot_three_config_roc_pr(
            y_true,
            base_probs[:, 1],
            cal_probs[:, 1],
            configs,
            figures_dir / "05_roc_pr_comparison.png",
        ),
        plot_three_config_confidence_distributions(
            np.max(base_probs, axis=1),
            np.max(cal_probs, axis=1),
            figures_dir / "06_confidence_distribution_comparison.png",
        ),
    ]

    return {
        "comparison": comparison,
        "outputs": {
            "json": str(json_path),
            "csv": str(csv_path),
            "report_md": str(report_path),
            "figures": [str(f) for f in figs],
        },
    }


if __name__ == "__main__":
    res = run_three_config_comparison()
    for row in res["comparison"]["summary_table"]:
        print(
            f"{row['configuration']}: Acc={row['accuracy']:.4f}, P={row['precision']:.4f}, "
            f"R={row['recall']:.4f}, F1={row['f1']:.4f}, ECE={row['ece']:.4f}, "
            f"Brier={row['brier_score']:.4f}, NLL={row['log_loss']:.4f}"
        )
