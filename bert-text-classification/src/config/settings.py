"""Centralized project paths, defaults, and experiment configuration loader.

All paths are derived dynamically from ``PROJECT_ROOT`` using ``pathlib`` so
the project remains portable across machines and operating systems.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# ============================================================
# Project Directory Paths (relative to repository project root)
# ============================================================
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
IMDB_RAW_DIR: Path = RAW_DATA_DIR / "aclImdb"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
STEP3_2_DATA_DIR: Path = PROCESSED_DATA_DIR / "step3_2"
STEP3_3_DATA_DIR: Path = PROCESSED_DATA_DIR / "step3_3"
PHASE4_DATA_DIR: Path = PROCESSED_DATA_DIR / "phase4"

# Finalized cleaned dataset paths (Phase 3 – Step 3.5)
CLEANED_TRAIN_PATH: Path = STEP3_3_DATA_DIR / "train_leakage_safe_cleaned.parquet"
CLEANED_TRAIN_DEDUP_PATH: Path = STEP3_3_DATA_DIR / "train_deduplicated_cleaned.parquet"
CLEANED_TEST_OFFICIAL_PATH: Path = STEP3_3_DATA_DIR / "test_official_cleaned.parquet"
CLEANED_TEST_OVERLAP_FREE_PATH: Path = STEP3_3_DATA_DIR / "test_overlap_free_cleaned.parquet"

# Phase 4 – Traditional ML experiment split paths (80/20 stratified)
PHASE4_TRAIN_PATH: Path = PHASE4_DATA_DIR / "train.parquet"
PHASE4_VAL_PATH: Path = PHASE4_DATA_DIR / "validation.parquet"
PHASE4_VAL_RATIO: float = 0.20
PHASE4_TFIDF_MAX_FEATURES: int = 20_000
PHASE4_TFIDF_NGRAM_RANGE: tuple[int, int] = (1, 2)
PHASE4_EVAL_METRICS: tuple[str, ...] = ("accuracy", "precision", "recall", "f1", "roc_auc")

# Schema & label conventions
TEXT_COLUMN: str = "review"
LABEL_COLUMN: str = "sentiment"
FILE_PATH_COLUMN: str = "file_path"
NEGATIVE_LABEL: int = 0
POSITIVE_LABEL: int = 1
TEXT_CLEANING_VERSION: str = "conservative_v1"

NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
SRC_DIR: Path = PROJECT_ROOT / "src"
MODELS_DIR: Path = PROJECT_ROOT / "models"
EXPERIMENTS_DIR: Path = PROJECT_ROOT / "experiments"
CONFIGS_DIR: Path = EXPERIMENTS_DIR / "configs"
DEFAULT_CONFIG_PATH: Path = CONFIGS_DIR / "default.yaml"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
APP_DIR: Path = PROJECT_ROOT / "app"
TESTS_DIR: Path = PROJECT_ROOT / "tests"

# ============================================================
# Default Reproducibility & Initial Training Configuration
# (Initial starting values — not final optimized hyperparameters)
# ============================================================
DEFAULT_SEED: int = 42
DEFAULT_MODEL_NAME: str = "bert-base-uncased"
DEFAULT_MAX_SEQ_LENGTH: int = 256
DEFAULT_NUM_LABELS: int = 2
DEFAULT_VALIDATION_SPLIT: float = 0.10
DEFAULT_BATCH_SIZE: int = 16
DEFAULT_LEARNING_RATE: float = 2e-5
DEFAULT_EPOCHS: int = 3

REQUIRED_CONFIG_SECTIONS = ("project", "dataset", "model", "training", "reproducibility")


def load_experiment_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load an experiment YAML configuration file into a dictionary.

    Args:
        config_path: Path to a YAML file. Defaults to ``DEFAULT_CONFIG_PATH``.

    Returns:
        Parsed configuration dictionary.
    """
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    if not isinstance(config, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(config).__name__}")

    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    """Validate essential keys and value ranges in an experiment configuration."""
    missing_sections = [s for s in REQUIRED_CONFIG_SECTIONS if s not in config]
    if missing_sections:
        raise ValueError(f"Missing required config sections: {missing_sections}")

    num_labels = config["dataset"].get("num_labels")
    if not isinstance(num_labels, int) or num_labels < 2:
        raise ValueError(f"dataset.num_labels must be an integer >= 2, got {num_labels!r}")

    val_split = config["dataset"].get("validation_split")
    if not isinstance(val_split, (int, float)) or not (0.0 < float(val_split) < 1.0):
        raise ValueError(f"dataset.validation_split must be in (0, 1), got {val_split!r}")

    max_len = config["model"].get("max_seq_length")
    if not isinstance(max_len, int) or not (1 <= max_len <= 512):
        raise ValueError(f"model.max_seq_length must be an integer in [1, 512], got {max_len!r}")

    if not config["model"].get("name"):
        raise ValueError("model.name must be a non-empty string")

    batch_size = config["training"].get("batch_size")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"training.batch_size must be a positive integer, got {batch_size!r}")

    lr = config["training"].get("learning_rate")
    if not isinstance(lr, (int, float)) or float(lr) <= 0.0:
        raise ValueError(f"training.learning_rate must be > 0, got {lr!r}")

    epochs = config["training"].get("epochs")
    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError(f"training.epochs must be a positive integer, got {epochs!r}")

    seed = config["reproducibility"].get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError(f"reproducibility.seed must be a non-negative integer, got {seed!r}")
