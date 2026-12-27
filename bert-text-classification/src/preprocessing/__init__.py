"""Text preprocessing modules for IMDb sentiment classification."""

from src.preprocessing.dataset_deduplicator import (
    deduplicate_dataset,
    exclude_overlapping_reviews,
    find_exact_duplicates,
    find_label_conflicts,
    find_train_test_overlap,
    prepare_leakage_aware_datasets,
)
from src.preprocessing.dataset_loader import (
    load_cleaned_parquet,
    load_test_official_dataset,
    load_test_overlap_free_dataset,
    load_train_dataset,
    load_train_dedup_audit_dataset,
    validate_cleaned_dataset,
)
from src.preprocessing.split_utils import prepare_experiment_split
from src.preprocessing.text_cleaner import (
    clean_dataframe,
    clean_text,
    decode_html_entities,
    normalize_encoding_artifacts,
    normalize_whitespace,
    remove_html_tags,
)

__all__ = [
    "clean_dataframe",
    "clean_text",
    "decode_html_entities",
    "normalize_encoding_artifacts",
    "normalize_whitespace",
    "remove_html_tags",
    "find_exact_duplicates",
    "find_train_test_overlap",
    "find_label_conflicts",
    "deduplicate_dataset",
    "exclude_overlapping_reviews",
    "prepare_leakage_aware_datasets",
    "validate_cleaned_dataset",
    "load_cleaned_parquet",
    "load_train_dataset",
    "load_train_dedup_audit_dataset",
    "load_test_official_dataset",
    "load_test_overlap_free_dataset",
    "prepare_experiment_split",
]
