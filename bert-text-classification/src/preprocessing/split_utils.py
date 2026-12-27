"""Deterministic post-cleaning deduplication and stratified train/val splitting."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config.settings import DEFAULT_SEED, LABEL_COLUMN, PHASE4_VAL_RATIO, TEXT_COLUMN
from src.preprocessing.dataset_deduplicator import deduplicate_dataset, find_label_conflicts


def prepare_experiment_split(
    train_df: pd.DataFrame,
    val_ratio: float = PHASE4_VAL_RATIO,
    random_state: int = DEFAULT_SEED,
    text_col: str = TEXT_COLUMN,
    label_col: str = LABEL_COLUMN,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Deduplicate exact post-cleaning collisions and create a stratified split.

    Raises:
        ValueError: If conflicting sentiment labels exist for identical texts,
            or if ``val_ratio`` is outside ``(0, 1)``.

    Returns:
        ``(train_split_df, val_split_df, n_duplicates_removed)``
    """
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio!r}")

    conflicts = find_label_conflicts(train_df, text_col=text_col, label_col=label_col)
    if not conflicts.empty:
        n_conf = int(conflicts[text_col].nunique())
        raise ValueError(
            f"Found {n_conf} conflicting-label duplicate review(s); refusing to silently choose a label."
        )

    dedup_df = deduplicate_dataset(train_df, text_col=text_col)
    n_removed = int(len(train_df) - len(dedup_df))

    train_split, val_split = train_test_split(
        dedup_df,
        test_size=val_ratio,
        stratify=dedup_df[label_col],
        random_state=random_state,
    )

    return (
        train_split.reset_index(drop=True).copy(),
        val_split.reset_index(drop=True).copy(),
        n_removed,
    )
