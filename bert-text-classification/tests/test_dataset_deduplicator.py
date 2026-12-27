"""Unit tests for exact duplicate detection and leakage-aware dataset prep."""

import pandas as pd
import pytest

from src.preprocessing.dataset_deduplicator import (
    deduplicate_dataset,
    exclude_overlapping_reviews,
    find_exact_duplicates,
    find_label_conflicts,
    find_train_test_overlap,
    prepare_leakage_aware_datasets,
)


def _sample_train() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "review": ["A", "B", "A", "C", "D"],
            "sentiment": [1, 0, 1, 1, 0],
            "file_path": ["t1", "t2", "t3", "t4", "t5"],
        }
    )


def _sample_test() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "review": ["C", "E", "E", "F"],
            "sentiment": [1, 0, 0, 1],
            "file_path": ["s1", "s2", "s3", "s4"],
        }
    )


def test_find_exact_duplicates() -> None:
    df = _sample_train()
    dups = find_exact_duplicates(df)
    assert list(dups["file_path"]) == ["t1", "t3"]


def test_deduplicate_keeps_first_occurrence_and_labels() -> None:
    df = _sample_train()
    dedup = deduplicate_dataset(df)
    assert list(dedup["review"]) == ["A", "B", "C", "D"]
    assert list(dedup["file_path"]) == ["t1", "t2", "t4", "t5"]
    assert list(dedup["sentiment"]) == [1, 0, 1, 0]


def test_find_train_test_overlap() -> None:
    overlap = find_train_test_overlap(_sample_train(), _sample_test())
    assert overlap == {"C"}


def test_exclude_overlapping_reviews() -> None:
    train_df = _sample_train()
    test_df = _sample_test()
    filtered = exclude_overlapping_reviews(train_df, test_df)
    assert "C" not in set(filtered["review"])
    assert len(filtered) == 4


def test_prepare_leakage_aware_datasets() -> None:
    train_df = _sample_train()
    test_df = _sample_test()
    train_snapshot = train_df.copy(deep=True)
    test_snapshot = test_df.copy(deep=True)

    prepared = prepare_leakage_aware_datasets(train_df, test_df)

    # Exact dataset contents
    assert list(prepared["train_deduplicated"]["review"]) == ["A", "B", "C", "D"]
    assert list(prepared["train_leakage_safe"]["review"]) == ["A", "B", "D"]
    assert list(prepared["test_official"]["review"]) == ["C", "E", "E", "F"]
    assert list(prepared["test_overlap_free"]["review"]) == ["E", "E", "F"]

    # Zero exact overlap
    assert not find_train_test_overlap(prepared["train_leakage_safe"], prepared["test_official"])
    assert not find_train_test_overlap(prepared["train_leakage_safe"], prepared["test_overlap_free"])

    # Original DataFrame immutability
    pd.testing.assert_frame_equal(train_df, train_snapshot)
    pd.testing.assert_frame_equal(test_df, test_snapshot)


def test_find_label_conflicts() -> None:
    df = pd.DataFrame({"review": ["X", "X", "Y"], "sentiment": [0, 1, 1]})
    conflicts = find_label_conflicts(df)
    assert len(conflicts) == 2
    assert set(conflicts["review"]) == {"X"}

    clean_df = pd.DataFrame({"review": ["X", "X", "Y"], "sentiment": [1, 1, 0]})
    assert find_label_conflicts(clean_df).empty


def test_empty_dataframe_handling() -> None:
    empty = pd.DataFrame(columns=["review", "sentiment", "file_path"])
    assert find_exact_duplicates(empty).empty
    assert find_train_test_overlap(empty, _sample_test()) == set()
    assert find_label_conflicts(empty).empty
    assert deduplicate_dataset(empty).empty
    assert exclude_overlapping_reviews(empty, _sample_test()).empty
    prepared = prepare_leakage_aware_datasets(empty, empty)
    assert all(df.empty for df in prepared.values())


def test_deterministic_output() -> None:
    run1 = prepare_leakage_aware_datasets(_sample_train(), _sample_test())
    run2 = prepare_leakage_aware_datasets(_sample_train(), _sample_test())
    for key in run1:
        pd.testing.assert_frame_equal(run1[key], run2[key])


def test_missing_column_raises_value_error() -> None:
    bad = pd.DataFrame({"text": ["hello"]})
    with pytest.raises(ValueError, match="Missing required column"):
        deduplicate_dataset(bad)
