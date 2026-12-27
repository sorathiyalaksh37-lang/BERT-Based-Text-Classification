"""BERT WordPiece tokenizer inspection and token-length analysis utilities.

Strictly analyzes the Phase 4 training and validation splits only. Never
downloads BERT model weights, never modifies configuration, and never accesses
official or supplemental test datasets.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from transformers import AutoTokenizer, PreTrainedTokenizerBase

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config.settings import (
    DEFAULT_CONFIG_PATH,
    EXPERIMENTS_DIR,
    PHASE4_TRAIN_PATH,
    PHASE4_VAL_PATH,
    REPORTS_DIR,
)
from src.models.bert.bert_config import load_bert_experiment_config, load_pretrained_bert_config
from src.preprocessing.dataset_loader import load_cleaned_parquet

DEFAULT_THRESHOLDS: tuple[int, ...] = (128, 256, 384, 512)
DEFAULT_FIGURES_DIR: Path = REPORTS_DIR / "figures" / "phase5" / "step5_2"
DEFAULT_OUTPUT_JSON: Path = EXPERIMENTS_DIR / "bert" / "tokenizer_analysis.json"


def load_bert_tokenizer(model_name: str | None = None, config_path: Path | str = DEFAULT_CONFIG_PATH) -> PreTrainedTokenizerBase:
    """Load the Hugging Face tokenizer using the centralized YAML model identifier."""
    if model_name is None:
        bert_cfg = load_bert_experiment_config(config_path)
        model_name = bert_cfg["model_name"]
    return AutoTokenizer.from_pretrained(model_name, use_fast=True)


def inspect_tokenizer_details(tokenizer: PreTrainedTokenizerBase) -> dict[str, Any]:
    """Extract tokenizer class, vocabulary size, fast flag, and special tokens."""
    special_tokens = {
        "cls_token": {"token": tokenizer.cls_token, "id": tokenizer.cls_token_id},
        "sep_token": {"token": tokenizer.sep_token, "id": tokenizer.sep_token_id},
        "pad_token": {"token": tokenizer.pad_token, "id": tokenizer.pad_token_id},
        "unk_token": {"token": tokenizer.unk_token, "id": tokenizer.unk_token_id},
        "mask_token": {"token": tokenizer.mask_token, "id": tokenizer.mask_token_id},
    }
    return {
        "tokenizer_class": tokenizer.__class__.__name__,
        "is_fast": bool(getattr(tokenizer, "is_fast", False)),
        "vocab_size": int(tokenizer.vocab_size),
        "model_max_length": int(tokenizer.model_max_length),
        "special_tokens": special_tokens,
    }


def compute_token_lengths(
    texts: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    batch_size: int = 1024,
    add_special_tokens: bool = True,
) -> np.ndarray:
    """Compute exact WordPiece token lengths (no truncation) in batches."""
    if not isinstance(texts, (list, tuple, pd.Series, np.ndarray)):
        raise TypeError(f"texts must be a sequence of strings, got {type(texts).__name__}")
    text_list = list(texts)
    if len(text_list) == 0:
        raise ValueError("texts must not be empty")
    for i, t in enumerate(text_list):
        if not isinstance(t, str):
            raise ValueError(f"texts[{i}] must be a string, got {type(t).__name__}")

    lengths: list[int] = []
    for start in range(0, len(text_list), batch_size):
        batch = text_list[start : start + batch_size]
        encoded = tokenizer(
            batch,
            add_special_tokens=add_special_tokens,
            truncation=False,
            padding=False,
            return_attention_mask=False,
            return_token_type_ids=False,
            verbose=False,
        )
        lengths.extend(len(ids) for ids in encoded["input_ids"])

    return np.asarray(lengths, dtype=int)


def compute_length_distribution_stats(
    lengths: Sequence[int] | np.ndarray,
    thresholds: Sequence[int] = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """Compute descriptive statistics and threshold-exceedance percentages."""
    arr = np.asarray(lengths, dtype=int)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("lengths must be a non-empty 1D array")

    total = int(arr.size)
    exceed_stats: dict[str, dict[str, Any]] = {}
    for thr in thresholds:
        cnt = int(np.sum(arr > thr))
        exceed_stats[f"gt_{thr}"] = {
            "threshold": int(thr),
            "count": cnt,
            "percentage": round(cnt / total * 100.0, 2),
        }

    return {
        "count": total,
        "min": int(arr.min()),
        "max": int(arr.max()),
        "mean": round(float(arr.mean()), 2),
        "median": round(float(np.median(arr)), 1),
        "p75": round(float(np.percentile(arr, 75)), 1),
        "p90": round(float(np.percentile(arr, 90)), 1),
        "p95": round(float(np.percentile(arr, 95)), 1),
        "p99": round(float(np.percentile(arr, 99)), 1),
        "exceeding": exceed_stats,
    }


def compute_truncation_impact(
    lengths: Sequence[int] | np.ndarray,
    max_length: int = 256,
) -> dict[str, Any]:
    """Quantify truncation impact at ``max_length`` (including special tokens)."""
    if not isinstance(max_length, int) or max_length < 1:
        raise ValueError(f"max_length must be a positive integer, got {max_length!r}")
    arr = np.asarray(lengths, dtype=int)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("lengths must be a non-empty 1D array")

    over_mask = arr > max_length
    n_total = int(arr.size)
    n_trunc = int(np.sum(over_mask))
    removed = np.maximum(arr - max_length, 0)
    total_tokens = int(arr.sum())
    retained_tokens = int(np.minimum(arr, max_length).sum())

    avg_removed_over = float(removed[over_mask].mean()) if n_trunc > 0 else 0.0
    max_removed = int(removed.max())

    return {
        "max_length": max_length,
        "total_reviews": n_total,
        "truncated_count": n_trunc,
        "truncated_percentage": round(n_trunc / n_total * 100.0, 2),
        "retained_count": n_total - n_trunc,
        "retained_percentage": round((n_total - n_trunc) / n_total * 100.0, 2),
        "avg_tokens_removed_among_truncated": round(avg_removed_over, 2),
        "max_tokens_removed": max_removed,
        "total_original_tokens": total_tokens,
        "total_retained_tokens": retained_tokens,
        "proportion_tokens_retained": round(retained_tokens / total_tokens, 4),
        "pct_tokens_retained": round(retained_tokens / total_tokens * 100.0, 2),
    }


def _save_visualizations(
    train_lengths: np.ndarray,
    val_lengths: np.ndarray,
    max_length: int,
    train_trunc: dict[str, Any],
    val_trunc: dict[str, Any],
    figures_dir: Path,
) -> list[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved: list[str] = []

    # 1. Train vs Validation Token-Length Distribution (Density)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.histplot(train_lengths, bins=70, stat="density", element="step", color="#4C72B0", alpha=0.45, label="Train (n=19,823)", ax=ax)
    sns.histplot(val_lengths, bins=70, stat="density", element="step", color="#DD8452", alpha=0.45, label="Validation (n=4,956)", ax=ax)
    ax.axvline(max_length, color="#C44E52", linestyle="--", linewidth=1.8, label=f"max_length = {max_length}")
    ax.axvline(512, color="#333333", linestyle=":", linewidth=1.5, label="BERT hard limit = 512")
    ax.set_title("BERT WordPiece Token-Length Distribution (Train vs. Validation)", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("WordPiece Token Length (incl. [CLS] & [SEP])", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_xlim(0, 1200)
    ax.legend(frameon=True)
    sns.despine(ax=ax, top=True, right=True)
    plt.tight_layout()
    p1 = figures_dir / "01_train_vs_val_token_lengths.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Training Token-Length Histogram with vertical line at 256
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.histplot(train_lengths, bins=70, color="#4C72B0", alpha=0.82, edgecolor="white", linewidth=0.3, ax=ax)
    ax.axvline(max_length, color="#C44E52", linestyle="--", linewidth=2.0, label=f"max_length = {max_length} ({train_trunc['truncated_percentage']:.1f}% truncated)")
    ax.axvline(np.median(train_lengths), color="#55A868", linestyle="-", linewidth=1.8, label=f"Median = {np.median(train_lengths):.0f} tokens")
    ax.set_title("Training Token-Length Histogram with 256-Token Threshold", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("WordPiece Token Length (incl. [CLS] & [SEP])", fontsize=11)
    ax.set_ylabel("Number of Reviews", fontsize=11)
    ax.set_xlim(0, 1200)
    ax.legend(frameon=True)
    sns.despine(ax=ax, top=True, right=True)
    plt.tight_layout()
    p2 = figures_dir / "02_token_length_histogram_256.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Cumulative Coverage Curve
    grid = np.arange(0, 1025, 16)
    tr_cov = [float(np.mean(train_lengths <= g) * 100.0) for g in grid]
    va_cov = [float(np.mean(val_lengths <= g) * 100.0) for g in grid]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(grid, tr_cov, color="#4C72B0", linewidth=2.2, label="Train Coverage")
    ax.plot(grid, va_cov, color="#DD8452", linewidth=2.0, linestyle="--", label="Validation Coverage")
    ax.axvline(max_length, color="#C44E52", linestyle="--", linewidth=1.5, label=f"256 tokens ({train_trunc['retained_percentage']:.1f}% train covered)")
    ax.axvline(512, color="#333333", linestyle=":", linewidth=1.5, label=f"512 tokens ({float(np.mean(train_lengths <= 512)*100):.1f}% train covered)")
    ax.set_title("Cumulative Percentage of Reviews Covered by Sequence Length", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("Maximum Sequence Length (WordPiece Tokens)", fontsize=11)
    ax.set_ylabel("Reviews Covered (%)", fontsize=11)
    ax.set_ylim(0, 105)
    ax.legend(loc="lower right", frameon=True)
    sns.despine(ax=ax, top=True, right=True)
    plt.tight_layout()
    p3 = figures_dir / "03_cumulative_coverage.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(str(p3))

    # 4. Truncation Impact Summary at 256 Tokens
    summary_df = pd.DataFrame(
        [
            {"Split": "Train", "Status": "Within 256", "Percentage": train_trunc["retained_percentage"]},
            {"Split": "Train", "Status": "Truncated (>256)", "Percentage": train_trunc["truncated_percentage"]},
            {"Split": "Validation", "Status": "Within 256", "Percentage": val_trunc["retained_percentage"]},
            {"Split": "Validation", "Status": "Truncated (>256)", "Percentage": val_trunc["truncated_percentage"]},
        ]
    )
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    sns.barplot(data=summary_df, x="Split", y="Percentage", hue="Status", palette={"Within 256": "#55A868", "Truncated (>256)": "#C44E52"}, ax=ax)
    ax.set_title(f"Truncation Impact Summary at max_length = {max_length}", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_ylabel("Percentage of Reviews (%)", fontsize=11)
    ax.set_ylim(0, 82)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=3, fontsize=10, fontweight="bold")
    ax.legend(title="Sequence Status", frameon=True)
    sns.despine(ax=ax, top=True, right=True)
    plt.tight_layout()
    p4 = figures_dir / "04_truncation_impact_256.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(str(p4))

    return saved


def run_tokenizer_analysis(
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    train_path: Path | str = PHASE4_TRAIN_PATH,
    val_path: Path | str = PHASE4_VAL_PATH,
    figures_dir: Path | str = DEFAULT_FIGURES_DIR,
    output_json: Path | str = DEFAULT_OUTPUT_JSON,
) -> dict[str, Any]:
    """Run complete Step 5.2 tokenizer analysis on train & validation only."""
    bert_cfg = load_bert_experiment_config(config_path)
    model_name = bert_cfg["model_name"]
    max_length = int(bert_cfg["max_length"])

    hf_cfg = load_pretrained_bert_config(model_name, num_labels=int(bert_cfg["num_labels"]))
    tokenizer = load_bert_tokenizer(model_name=model_name)
    tok_details = inspect_tokenizer_details(tokenizer)

    # Verify vocab size matches Step 5.1 AutoConfig
    vocab_match = tok_details["vocab_size"] == int(hf_cfg.vocab_size)
    if not vocab_match:
        raise ValueError(
            f"Vocab size mismatch: tokenizer={tok_details['vocab_size']} vs config={hf_cfg.vocab_size}"
        )

    train_df = load_cleaned_parquet(train_path)
    val_df = load_cleaned_parquet(val_path)

    train_lengths = compute_token_lengths(train_df["review"], tokenizer, add_special_tokens=True)
    val_lengths = compute_token_lengths(val_df["review"], tokenizer, add_special_tokens=True)

    train_stats = compute_length_distribution_stats(train_lengths)
    val_stats = compute_length_distribution_stats(val_lengths)
    train_trunc = compute_truncation_impact(train_lengths, max_length=max_length)
    val_trunc = compute_truncation_impact(val_lengths, max_length=max_length)

    # Sample WordPiece demonstrations
    sample_words = ["unbelievable", "cinematography", "disappointing", "anti-hero", "overacted"]
    wordpiece_examples = {w: tokenizer.tokenize(w) for w in sample_words}

    # Sample special-token placement example from train_df
    short_idx = int(np.argmin(np.abs(train_lengths - 32)))
    sample_review = train_df.iloc[short_idx]["review"]
    encoded_sample = tokenizer(sample_review, add_special_tokens=True, truncation=True, max_length=32)
    sample_tokens = tokenizer.convert_ids_to_tokens(encoded_sample["input_ids"])

    # Representative truncated reviews (>256 tokens)
    over_indices = np.where(train_lengths > max_length)[0][:3]
    truncated_examples = [
        {
            "file_path": str(train_df.iloc[int(i)]["file_path"]),
            "sentiment": int(train_df.iloc[int(i)]["sentiment"]),
            "token_length": int(train_lengths[int(i)]),
            "tokens_removed": int(train_lengths[int(i)] - max_length),
            "preview": str(train_df.iloc[int(i)]["review"])[:160],
        }
        for i in over_indices
    ]

    figures = _save_visualizations(
        train_lengths=train_lengths,
        val_lengths=val_lengths,
        max_length=max_length,
        train_trunc=train_trunc,
        val_trunc=val_trunc,
        figures_dir=Path(figures_dir),
    )

    result = {
        "model_name": model_name,
        "configured_max_length": max_length,
        "tokenizer_details": tok_details,
        "vocab_size_matches_config": vocab_match,
        "wordpiece_examples": wordpiece_examples,
        "special_token_sample": {
            "file_path": str(train_df.iloc[short_idx]["file_path"]),
            "review_preview": sample_review[:160],
            "tokens": sample_tokens,
            "input_ids": encoded_sample["input_ids"],
        },
        "train_stats": train_stats,
        "val_stats": val_stats,
        "train_truncation_256": train_trunc,
        "val_truncation_256": val_trunc,
        "truncated_examples": truncated_examples,
        "figures": figures,
    }

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = run_tokenizer_analysis()
    td = res["tokenizer_details"]
    print("=== TOKENIZER DETAILS ===")
    print(f"Class: {td['tokenizer_class']} | is_fast: {td['is_fast']} | vocab_size: {td['vocab_size']} | match_config: {res['vocab_size_matches_config']} | model_max_length: {td['model_max_length']}")
    print("Special tokens:", td["special_tokens"])
    print("WordPiece examples:", res["wordpiece_examples"])
    print("\n=== TRAIN TOKEN-LENGTH STATS ===")
    print(json.dumps(res["train_stats"], indent=2))
    print("\n=== VAL TOKEN-LENGTH STATS ===")
    print(json.dumps(res["val_stats"], indent=2))
    print("\n=== TRUNCATION AT 256 (TRAIN) ===")
    print(json.dumps(res["train_truncation_256"], indent=2))
    print("\n=== TRUNCATION AT 256 (VAL) ===")
    print(json.dumps(res["val_truncation_256"], indent=2))
    print("\n=== SAMPLE TRUNCATED REVIEWS ===")
    for ex in res["truncated_examples"]:
        print(" ", ex)
    print(f"\nSaved {len(res['figures'])} figures to {DEFAULT_FIGURES_DIR}")
