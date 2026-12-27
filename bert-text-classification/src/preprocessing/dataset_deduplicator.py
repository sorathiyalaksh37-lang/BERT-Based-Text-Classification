"""Exact duplicate detection and leakage-aware dataset preparation utilities.

Uses exact raw text matching only (no fuzzy matching, embeddings, or semantic
similarity). All functions are pure and deterministic: input DataFrames are
never mutated.
"""

from __future__ import annotations

import pandas as pd


def find_exact_duplicates(df: pd.DataFrame, text_col: str = "review") -> pd.DataFrame:
    """Return all rows whose exact text appears more than once in ``df``.

    Args:
        df: Input DataFrame.
        text_col: Column containing raw review text.

    Returns:
        Copy of ``df`` containing every row participating in an exact duplicate group.
    """
    _validate_columns(df, [text_col])
    if df.empty:
        return df.copy()
    mask = df.duplicated(subset=[text_col], keep=False)
    return df.loc[mask].copy()


def find_train_test_overlap(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    text_col: str = "review",
) -> set[str]:
    """Identify unique exact review texts appearing in both train and test DataFrames."""
    _validate_columns(train_df, [text_col])
    _validate_columns(test_df, [text_col])
    if train_df.empty or test_df.empty:
        return set()
    return set(train_df[text_col].tolist()) & set(test_df[text_col].tolist())


def find_label_conflicts(
    df: pd.DataFrame,
    text_col: str = "review",
    label_col: str = "sentiment",
) -> pd.DataFrame:
    """Return rows whose exact text is associated with more than one unique label."""
    _validate_columns(df, [text_col, label_col])
    if df.empty:
        return df.copy()
    n_labels = df.groupby(text_col, sort=False)[label_col].nunique(dropna=False)
    conflicting_texts = set(n_labels[n_labels > 1].index)
    if not conflicting_texts:
        return df.iloc[0:0].copy()
    return df.loc[df[text_col].isin(conflicting_texts)].copy()


def deduplicate_dataset(df: pd.DataFrame, text_col: str = "review") -> pd.DataFrame:
    """Remove exact duplicate texts, deterministically keeping the first occurrence."""
    _validate_columns(df, [text_col])
    if df.empty:
        return df.copy().reset_index(drop=True)
    return df.drop_duplicates(subset=[text_col], keep="first").reset_index(drop=True).copy()


def exclude_overlapping_reviews(
    source_df: pd.DataFrame,
    reference_df: pd.DataFrame,
    text_col: str = "review",
) -> pd.DataFrame:
    """Return a copy of ``source_df`` excluding exact texts found in ``reference_df``."""
    _validate_columns(source_df, [text_col])
    _validate_columns(reference_df, [text_col])
    if source_df.empty or reference_df.empty:
        return source_df.reset_index(drop=True).copy()
    ref_texts = set(reference_df[text_col].tolist())
    mask = ~source_df[text_col].isin(ref_texts)
    return source_df.loc[mask].reset_index(drop=True).copy()


def prepare_leakage_aware_datasets(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    text_col: str = "review",
    label_col: str = "sentiment",
) -> dict[str, pd.DataFrame]:
    """Build the four duplicate-aware and leakage-aware IMDb dataset views.

    Returns a dictionary containing:
        - ``train_deduplicated``: ``train_df`` deduplicated (keep first occurrence).
        - ``train_leakage_safe``: ``train_deduplicated`` minus exact texts in ``test_df``.
        - ``test_official``: unmodified copy of the original official ``test_df``.
        - ``test_overlap_free``: ``test_df`` minus exact texts in original ``train_df``.
    """
    _validate_columns(train_df, [text_col, label_col])
    _validate_columns(test_df, [text_col, label_col])

    train_deduplicated = deduplicate_dataset(train_df, text_col=text_col)
    train_leakage_safe = exclude_overlapping_reviews(train_deduplicated, test_df, text_col=text_col)
    test_official = test_df.reset_index(drop=True).copy()
    test_overlap_free = exclude_overlapping_reviews(test_df, train_df, text_col=text_col)

    return {
        "train_deduplicated": train_deduplicated,
        "train_leakage_safe": train_leakage_safe,
        "test_official": test_official,
        "test_overlap_free": test_overlap_free,
    }


def _validate_columns(df: pd.DataFrame, required: list[str]) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {missing}")
