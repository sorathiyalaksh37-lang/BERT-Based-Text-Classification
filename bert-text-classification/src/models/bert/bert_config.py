"""Centralized BERT configuration loading, validation, and architecture inspection.

Uses Hugging Face ``AutoConfig`` ONLY — does NOT download or instantiate full
pretrained model weights.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from transformers import AutoConfig, PretrainedConfig

from src.config.settings import DEFAULT_CONFIG_PATH, DEFAULT_MODEL_NAME, load_experiment_config

DEFAULT_BERT_MODEL_NAME: str = DEFAULT_MODEL_NAME

# Canonical architectural dimensions for bert-base-uncased
EXPECTED_BERT_BASE_SPECS: dict[str, Any] = {
    "model_type": "bert",
    "num_hidden_layers": 12,
    "num_attention_heads": 12,
    "hidden_size": 768,
    "intermediate_size": 3072,
    "vocab_size": 30522,
    "max_position_embeddings": 512,
    "type_vocab_size": 2,
}


def validate_bert_experiment_config(bert_cfg: dict[str, Any]) -> None:
    """Validate the ``bert`` section from the centralized YAML experiment config."""
    required_keys = (
        "model_name",
        "max_length",
        "num_labels",
        "random_seed",
        "num_epochs",
        "learning_rate",
        "batch_size",
    )
    missing = [k for k in required_keys if k not in bert_cfg]
    if missing:
        raise ValueError(f"Missing required bert config key(s): {missing}")

    if not isinstance(bert_cfg["model_name"], str) or not bert_cfg["model_name"].strip():
        raise ValueError(f"bert.model_name must be a non-empty string, got {bert_cfg['model_name']!r}")

    max_len = bert_cfg["max_length"]
    if not isinstance(max_len, int) or isinstance(max_len, bool) or not (1 <= max_len <= 512):
        raise ValueError(f"bert.max_length must be an integer in [1, 512], got {max_len!r}")

    num_labels = bert_cfg["num_labels"]
    if not isinstance(num_labels, int) or isinstance(num_labels, bool) or num_labels < 2:
        raise ValueError(f"bert.num_labels must be an integer >= 2, got {num_labels!r}")

    seed = bert_cfg["random_seed"]
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError(f"bert.random_seed must be a non-negative integer, got {seed!r}")

    epochs = bert_cfg["num_epochs"]
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
        raise ValueError(f"bert.num_epochs must be a positive integer, got {epochs!r}")

    lr = bert_cfg["learning_rate"]
    if not isinstance(lr, (int, float)) or isinstance(lr, bool) or float(lr) <= 0.0:
        raise ValueError(f"bert.learning_rate must be a positive number, got {lr!r}")

    batch_size = bert_cfg["batch_size"]
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError(f"bert.batch_size must be a positive integer, got {batch_size!r}")


def load_bert_experiment_config(config_path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load and validate the ``bert`` section from ``experiments/configs/default.yaml``."""
    full_cfg = load_experiment_config(config_path)
    if "bert" not in full_cfg or not isinstance(full_cfg["bert"], dict):
        raise ValueError(f"Missing 'bert' mapping in configuration file: {config_path}")
    bert_cfg = dict(full_cfg["bert"])
    validate_bert_experiment_config(bert_cfg)
    return bert_cfg


def load_pretrained_bert_config(
    model_name: str = DEFAULT_BERT_MODEL_NAME,
    num_labels: int = 2,
    local_files_only: bool = False,
) -> PretrainedConfig:
    """Load Hugging Face ``AutoConfig`` (JSON config only; no model weights)."""
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError(f"model_name must be a non-empty string, got {model_name!r}")
    if not isinstance(num_labels, int) or isinstance(num_labels, bool) or num_labels < 2:
        raise ValueError(f"num_labels must be an integer >= 2, got {num_labels!r}")

    try:
        cfg = AutoConfig.from_pretrained(
            model_name,
            num_labels=num_labels,
            local_files_only=local_files_only,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load Hugging Face AutoConfig for {model_name!r}: {exc}"
        ) from exc

    return cfg


def validate_bert_base_config(config: PretrainedConfig) -> None:
    """Verify loaded ``PretrainedConfig`` matches expected BERT-base dimensions."""
    mismatches: list[str] = []
    for attr, expected in EXPECTED_BERT_BASE_SPECS.items():
        actual = getattr(config, attr, None)
        if actual != expected:
            mismatches.append(f"{attr}: expected {expected!r}, got {actual!r}")

    if mismatches:
        raise ValueError(
            "Loaded config does not match BERT-base specifications: " + "; ".join(mismatches)
        )


def estimate_parameter_count(config: PretrainedConfig, num_labels: int = 2) -> dict[str, int]:
    """Compute exact analytical parameter counts from BERT architecture dimensions."""
    h = int(config.hidden_size)
    layers = int(config.num_hidden_layers)
    inter = int(config.intermediate_size)
    vocab = int(config.vocab_size)
    max_pos = int(config.max_position_embeddings)
    type_vocab = int(config.type_vocab_size)

    embeddings = (vocab * h) + (max_pos * h) + (type_vocab * h) + (2 * h)
    per_layer = 4 * (h * h + h) + (2 * h) + (h * inter + inter) + (inter * h + h) + (2 * h)
    all_layers = layers * per_layer
    pooler = h * h + h
    cls_head = h * num_labels + num_labels
    encoder_total = embeddings + all_layers + pooler
    total_with_head = encoder_total + cls_head

    return {
        "embeddings": embeddings,
        "encoder_layers": all_layers,
        "pooler": pooler,
        "encoder_total": encoder_total,
        "classification_head": cls_head,
        "total_for_sequence_classification": total_with_head,
    }


def get_architecture_summary(config: PretrainedConfig, num_labels: int = 2) -> dict[str, Any]:
    """Return a structured summary of key BERT architecture properties."""
    return {
        "architectures": list(getattr(config, "architectures", [])),
        "model_type": getattr(config, "model_type", None),
        "num_hidden_layers": int(config.num_hidden_layers),
        "num_attention_heads": int(config.num_attention_heads),
        "hidden_size": int(config.hidden_size),
        "intermediate_size": int(config.intermediate_size),
        "vocab_size": int(config.vocab_size),
        "max_position_embeddings": int(config.max_position_embeddings),
        "type_vocab_size": int(config.type_vocab_size),
        "hidden_act": getattr(config, "hidden_act", None),
        "num_labels": num_labels,
        "estimated_parameters": estimate_parameter_count(config, num_labels=num_labels),
    }
