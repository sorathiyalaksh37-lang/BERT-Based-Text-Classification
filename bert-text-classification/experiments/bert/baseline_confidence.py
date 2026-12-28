"""Phase 8 – Step 8.2: Baseline Confidence Analysis & Raw Logit Extraction.

Loads the fine-tuned BERT checkpoint (`models/bert/best_checkpoint/`) and
evaluates ONLY `data/processed/phase4/validation.parquet` in exact row order,
saving raw logits, baseline calibration metrics, confidence analysis, and plots.

Never retrains BERT, modifies the checkpoint, or accesses test datasets.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config.settings import (
    DEFAULT_CONFIG_PATH,
    EXPERIMENTS_DIR,
    MODELS_DIR,
    PHASE4_VAL_PATH,
    REPORTS_DIR,
)
from src.evaluation.calibration import (
    analyze_confidence,
    compute_calibration_metrics,
    plot_confidence_distribution,
    plot_confidence_vs_correctness,
    plot_reliability_diagram,
)
from src.models.bert.checkpointing import load_best_checkpoint
from src.models.bert.data_loader import create_eval_dataloader
from src.models.bert.predictor import extract_logits_and_predictions
from src.preprocessing.dataset_loader import load_cleaned_parquet
from src.utils.reproducibility import get_device, set_seed

BASELINE_OUTPUT_DIR: Path = EXPERIMENTS_DIR / "bert" / "phase8_calibration" / "baseline"
BASELINE_FIGURES_DIR: Path = REPORTS_DIR / "figures" / "phase8" / "step8_2_baseline"
CHECKPOINT_DIR: Path = MODELS_DIR / "bert" / "best_checkpoint"


def run_baseline_confidence_analysis(
    checkpoint_dir: Path = CHECKPOINT_DIR,
    val_path: Path = PHASE4_VAL_PATH,
    config_path: Path = DEFAULT_CONFIG_PATH,
    output_dir: Path = BASELINE_OUTPUT_DIR,
    figures_dir: Path = BASELINE_FIGURES_DIR,
) -> dict[str, Any]:
    """Extract raw validation logits and compute baseline calibration outputs."""
    set_seed(42)
    device = get_device()

    model, tokenizer, checkpoint_meta = load_best_checkpoint(checkpoint_dir, device=device)

    # Load validation DataFrame directly to verify exact row-order alignment
    val_df = load_cleaned_parquet(val_path, return_xy=False)
    expected_labels = val_df["sentiment"].to_numpy(dtype=np.int64)

    val_loader, loader_meta = create_eval_dataloader(
        data_path=val_path,
        config_path=config_path,
        tokenizer=tokenizer,
    )

    extracted = extract_logits_and_predictions(model, val_loader, device=device)
    logits = extracted["logits"]
    probs = extracted["probabilities"]
    preds = extracted["predictions"]
    labels = extracted["labels"]
    confidence = extracted["confidence"]
    is_correct = extracted["is_correct"]

    # Strict validation checks
    n_expected = len(val_df)
    if logits.shape != (n_expected, 2):
        raise ValueError(f"Expected logits shape ({n_expected}, 2), got {logits.shape}")
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite values found in extracted logits")
    if (probs < 0.0).any() or (probs > 1.0).any():
        raise ValueError("Probabilities outside [0, 1]")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("Probability rows do not sum to ~1.0")
    if not np.array_equal(labels, expected_labels):
        raise ValueError("Extracted label order does not match validation.parquet row order")

    metrics = compute_calibration_metrics(labels, probs, n_bins=15)
    conf_analysis = analyze_confidence(labels, probs, high_conf_threshold=0.90)

    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    pred_df = pd.DataFrame(
        {
            "negative_logit": logits[:, 0],
            "positive_logit": logits[:, 1],
            "negative_probability": probs[:, 0],
            "positive_probability": probs[:, 1],
            "predicted_sentiment": preds,
            "actual_sentiment": labels,
            "is_correct": is_correct,
            "confidence": confidence,
        }
    )
    pred_csv_path = output_dir / "baseline_validation_predictions.csv"
    pred_df.to_csv(pred_csv_path, index=False)

    logits_npz_path = output_dir / "baseline_validation_logits.npz"
    np.savez_compressed(
        logits_npz_path,
        logits=logits,
        probabilities=probs,
        predictions=preds,
        labels=labels,
        confidence=confidence,
        is_correct=is_correct,
    )

    metrics_payload: dict[str, Any] = {
        "step": "Phase 8 - Step 8.2: Baseline Confidence Analysis",
        "device": str(device),
        "checkpoint_dir": str(checkpoint_dir),
        "checkpoint_best_epoch": checkpoint_meta.get("best_epoch"),
        "validation_path": str(val_path),
        "samples_processed": int(n_expected),
        "loader_metadata": loader_meta,
        "metrics": metrics,
    }
    metrics_json_path = output_dir / "baseline_metrics.json"
    metrics_json_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    conf_json_path = output_dir / "baseline_confidence_analysis.json"
    conf_json_path.write_text(json.dumps(conf_analysis, indent=2), encoding="utf-8")

    fig1 = plot_confidence_distribution(
        confidence,
        is_correct,
        figures_dir / "01_confidence_distribution.png",
    )
    fig2 = plot_reliability_diagram(
        metrics["ece_bins"],
        metrics["ece"],
        figures_dir / "02_reliability_diagram.png",
    )
    fig3 = plot_confidence_vs_correctness(
        confidence,
        is_correct,
        figures_dir / "03_confidence_vs_correctness.png",
    )

    return {
        "device": str(device),
        "samples_processed": int(n_expected),
        "logits_shape": list(logits.shape),
        "metrics": metrics,
        "confidence_analysis": conf_analysis,
        "outputs": {
            "predictions_csv": str(pred_csv_path),
            "logits_npz": str(logits_npz_path),
            "metrics_json": str(metrics_json_path),
            "confidence_analysis_json": str(conf_json_path),
            "figures": [str(fig1), str(fig2), str(fig3)],
        },
    }


if __name__ == "__main__":
    summary = run_baseline_confidence_analysis()
    m = summary["metrics"]
    print(f"Device: {summary['device']} | Samples: {summary['samples_processed']} | Logits: {summary['logits_shape']}")
    print(
        f"Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} | Rec={m['recall']:.4f} | "
        f"F1={m['f1']:.4f} | ROC-AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f}"
    )
    print(
        f"ECE(15)={m['ece']:.4f} | MCE={m['mce']:.4f} | Brier={m['brier_score']:.4f} | "
        f"LogLoss={m['log_loss']:.4f}"
    )
