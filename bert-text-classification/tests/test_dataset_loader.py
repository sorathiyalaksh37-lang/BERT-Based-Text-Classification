"""Unit tests for the unified finalized IMDb dataset loader."""

from pathlib import Path

import pandas as pd
import pytest

from src.preprocessing.dataset_loader import (
    load_cleaned_parquet,
    load_test_official_dataset,
    load_test_overlap_free_dataset,
    load_train_dataset,
    load_train_dedup_audit_dataset,
    validate_cleaned_dataset,
)


def _valid_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "review": ["Great movie!<br />", "Not bad, don't miss it."],
            "sentiment": [1, 0],
            "file_path": ["a.txt", "b.txt"],
        }
    )


def test_load_finalized_datasets_counts_and_consistency() -> None:
    train_df = load_train_dataset()
    audit_df = load_train_dedup_audit_dataset()
    test_off_df = load_test_official_dataset()
    test_free_df = load_test_overlap_free_dataset()

    assert len(train_df) == 24_781
    assert len(audit_df) == 24_904
    assert len(test_off_df) == 25_000
    assert len(test_free_df) == 24_877

    # Repeated loading produces identical results
    train_df_2 = load_train_dataset()
    pd.testing.assert_frame_equal(train_df, train_df_2)


def test_return_xy_format() -> None:
    X, y = load_train_dataset(return_xy=True)
    assert isinstance(X, pd.Series)
    assert isinstance(y, pd.Series)
    assert len(X) == len(y) == 24_781
    assert set(y.unique().tolist()) == {0, 1}


def test_no_unintended_text_transformation_on_load(tmp_path: Path) -> None:
    # Ensure loader does NOT re-run clean_text() when reading a Parquet file
    raw = _valid_df()
    p = tmp_path / "sample.parquet"
    raw.to_parquet(p, index=False)

    loaded = load_cleaned_parquet(p)
    assert loaded.loc[0, "review"] == "Great movie!<br />"
    pd.testing.assert_frame_equal(loaded, raw)


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Cleaned dataset file not found"):
        load_cleaned_parquet(tmp_path / "does_not_exist.parquet")


def test_validate_missing_columns() -> None:
    bad = pd.DataFrame({"review": ["ok"], "sentiment": [1]})
    with pytest.raises(ValueError, match="Missing required column"):
        validate_cleaned_dataset(bad)


def test_validate_invalid_labels() -> None:
    bad = _valid_df()
    bad["sentiment"] = [1, 2]
    with pytest.raises(ValueError, match="Invalid sentiment label"):
        validate_cleaned_dataset(bad)


def test_validate_non_integer_label_dtype() -> None:
    bad = _valid_df()
    bad["sentiment"] = [1.0, 0.0]
    with pytest.raises(ValueError, match="integer dtype"):
        validate_cleaned_dataset(bad)


def test_validate_empty_and_whitespace_text() -> None:
    bad = _valid_df()
    bad.loc[1, "review"] = "   "
    with pytest.raises(ValueError, match="empty or whitespace-only"):
        validate_cleaned_dataset(bad)


def test_validate_null_text() -> None:
    bad = _valid_df()
    bad.loc[0, "review"] = None
    with pytest.raises(ValueError, match="missing"):
        validate_cleaned_dataset(bad)
