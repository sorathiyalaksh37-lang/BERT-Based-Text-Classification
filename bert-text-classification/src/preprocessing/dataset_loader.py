"""Unified loader and validator for finalized cleaned IMDb datasets.

Loads the pre-cleaned Parquet datasets produced in Phase 3 without applying
``clean_text()`` a second time, and validates schema, dtypes, label values
(``{0, 1}``), and non-empty review text.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import pandas as pd

from src.config.settings import (
    CLEANED_TEST_OFFICIAL_PATH,
    CLEANED_TEST_OVERLAP_FREE_PATH,
    CLEANED_TRAIN_DEDUP_PATH,
    CLEANED_TRAIN_PATH,
    FILE_PATH_COLUMN,
    LABEL_COLUMN,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    TEXT_COLUMN,
)

REQUIRED_COLUMNS: tuple[str, ...] = (TEXT_COLUMN, LABEL_COLUMN, FILE_PATH_COLUMN)
VALID_LABELS: set[int] = {NEGATIVE_LABEL, POSITIVE_LABEL}

DatasetReturn = Union[pd.DataFrame, Tuple[pd.Series, pd.Series]]


def validate_cleaned_dataset(
    df: pd.DataFrame,
    text_col: str = TEXT_COLUMN,
    label_col: str = LABEL_COLUMN,
    required_cols: tuple[str, ...] = REQUIRED_COLUMNS,
) -> pd.DataFrame:
    """Validate columns, dtypes, labels (strictly ``{0, 1}``), and non-empty text.

    Args:
        df: Loaded DataFrame to validate.
        text_col: Column containing cleaned review strings.
        label_col: Column containing integer sentiment labels.
        required_cols: Columns required to exist in ``df``.

    Returns:
        The validated DataFrame (unmodified).

    Raises:
        ValueError: If required columns are missing, text contains nulls/empties,
            or sentiment labels contain invalid/null values.
    """
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {missing}")

    if df[text_col].isna().any():
        n_na = int(df[text_col].isna().sum())
        raise ValueError(f"Found {n_na} missing (NaN/None) values in {text_col!r}")

    if not df[text_col].map(lambda x: isinstance(x, str)).all():
        raise ValueError(f"All values in {text_col!r} must be strings")

    empty_mask = df[text_col].str.strip().str.len() == 0
    if empty_mask.any():
        n_empty = int(empty_mask.sum())
        raise ValueError(f"Found {n_empty} empty or whitespace-only reviews in {text_col!r}")

    if df[label_col].isna().any():
        n_na_lbl = int(df[label_col].isna().sum())
        raise ValueError(f"Found {n_na_lbl} missing values in {label_col!r}")

    if not pd.api.types.is_integer_dtype(df[label_col]):
        raise ValueError(f"Column {label_col!r} must have integer dtype, got {df[label_col].dtype}")

    unique_labels = set(df[label_col].unique().tolist())
    if not unique_labels.issubset(VALID_LABELS):
        invalid = sorted(unique_labels - VALID_LABELS)
        raise ValueError(f"Invalid sentiment label(s) in {label_col!r}: {invalid}. Expected subset of {sorted(VALID_LABELS)}")

    return df


def load_cleaned_parquet(
    path: Path | str,
    return_xy: bool = False,
    text_col: str = TEXT_COLUMN,
    label_col: str = LABEL_COLUMN,
) -> DatasetReturn:
    """Load and validate an already-cleaned Parquet dataset without re-cleaning.

    Args:
        path: Path to the Parquet file.
        return_xy: If ``True``, return ``(texts, labels)`` tuple of Series.
        text_col: Text column name.
        label_col: Label column name.

    Returns:
        Validated DataFrame, or ``(df[text_col], df[label_col])`` if ``return_xy=True``.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Cleaned dataset file not found: {file_path}")

    df = pd.read_parquet(file_path)
    validate_cleaned_dataset(df, text_col=text_col, label_col=label_col)

    if return_xy:
        return df[text_col].copy(), df[label_col].copy()
    return df


def load_train_dataset(
    path: Path | str = CLEANED_TRAIN_PATH,
    return_xy: bool = False,
) -> DatasetReturn:
    """Load the finalized leakage-safe cleaned training dataset (24,781 rows)."""
    return load_cleaned_parquet(path, return_xy=return_xy)


def load_train_dedup_audit_dataset(
    path: Path | str = CLEANED_TRAIN_DEDUP_PATH,
    return_xy: bool = False,
) -> DatasetReturn:
    """Load the deduplicated cleaned training dataset kept for audit/comparison (24,904 rows)."""
    return load_cleaned_parquet(path, return_xy=return_xy)


def load_test_official_dataset(
    path: Path | str = CLEANED_TEST_OFFICIAL_PATH,
    return_xy: bool = False,
) -> DatasetReturn:
    """Load the official cleaned IMDb test dataset (25,000 rows)."""
    return load_cleaned_parquet(path, return_xy=return_xy)


def load_test_overlap_free_dataset(
    path: Path | str = CLEANED_TEST_OVERLAP_FREE_PATH,
    return_xy: bool = False,
) -> DatasetReturn:
    """Load the supplemental overlap-free cleaned test dataset (24,877 rows)."""
    return load_cleaned_parquet(path, return_xy=return_xy)
