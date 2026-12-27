"""Unit tests for post-cleaning collision removal and stratified splitting."""

import pandas as pd
import pytest

from src.preprocessing.dataset_deduplicator import find_train_test_overlap
from src.preprocessing.split_utils import prepare_experiment_split


def _synthetic_df() -> pd.DataFrame:
    rows = []
    # 10 unique pos + 1 duplicate pos + 10 unique neg + 1 duplicate neg
    for i in range(10):
        rows.append({"review": f"pos review {i}", "sentiment": 1, "file_path": f"p{i}"})
        rows.append({"review": f"neg review {i}", "sentiment": 0, "file_path": f"n{i}"})
    rows.append({"review": "pos review 0", "sentiment": 1, "file_path": "p0_dup"})
    rows.append({"review": "neg review 0", "sentiment": 0, "file_path": "n0_dup"})
    return pd.DataFrame(rows)


def test_deduplicates_collisions_and_splits_stratified() -> None:
    df = _synthetic_df()
    tr, va, n_removed = prepare_experiment_split(df, val_ratio=0.20, random_state=42)

    assert n_removed == 2
    assert len(tr) == 16
    assert len(va) == 4
    # Stratified 50/50
    assert int((tr["sentiment"] == 1).sum()) == 8
    assert int((tr["sentiment"] == 0).sum()) == 8
    assert int((va["sentiment"] == 1).sum()) == 2
    assert int((va["sentiment"] == 0).sum()) == 2
    # Zero exact overlap
    assert len(find_train_test_overlap(tr, va)) == 0


def test_deterministic_split() -> None:
    df = _synthetic_df()
    tr1, va1, r1 = prepare_experiment_split(df, val_ratio=0.20, random_state=42)
    tr2, va2, r2 = prepare_experiment_split(df, val_ratio=0.20, random_state=42)

    assert r1 == r2
    pd.testing.assert_frame_equal(tr1, tr2)
    pd.testing.assert_frame_equal(va1, va2)


def test_conflicting_label_duplicate_raises() -> None:
    df = pd.DataFrame(
        {
            "review": ["same text", "same text", "other"],
            "sentiment": [0, 1, 1],
            "file_path": ["a", "b", "c"],
        }
    )
    with pytest.raises(ValueError, match="conflicting-label duplicate"):
        prepare_experiment_split(df)


def test_invalid_val_ratio_raises() -> None:
    with pytest.raises(ValueError, match="val_ratio must be in"):
        prepare_experiment_split(_synthetic_df(), val_ratio=1.5)
