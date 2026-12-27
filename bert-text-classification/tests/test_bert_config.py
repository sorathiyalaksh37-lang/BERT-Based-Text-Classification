"""Unit tests for BERT architecture inspection and YAML configuration."""

import copy

import pytest

from src.models.bert.bert_config import (
    DEFAULT_BERT_MODEL_NAME,
    estimate_parameter_count,
    get_architecture_summary,
    load_bert_experiment_config,
    load_pretrained_bert_config,
    validate_bert_base_config,
    validate_bert_experiment_config,
)


def test_load_bert_experiment_config_values() -> None:
    cfg = load_bert_experiment_config()
    assert cfg["model_name"] == "bert-base-uncased"
    assert cfg["num_labels"] == 2
    assert 1 <= cfg["max_length"] <= 512
    assert cfg["max_length"] == 256
    assert cfg["random_seed"] == 42
    assert cfg["num_epochs"] == 3
    assert cfg["learning_rate"] == pytest.approx(2e-5)
    assert cfg["batch_size"] == 16


def test_bert_experiment_config_reproducible() -> None:
    assert load_bert_experiment_config() == load_bert_experiment_config()


def test_load_pretrained_bert_config_and_dimensions() -> None:
    hf_cfg = load_pretrained_bert_config(DEFAULT_BERT_MODEL_NAME, num_labels=2)
    validate_bert_base_config(hf_cfg)
    summary = get_architecture_summary(hf_cfg, num_labels=2)

    assert summary["model_type"] == "bert"
    assert summary["num_hidden_layers"] == 12
    assert summary["num_attention_heads"] == 12
    assert summary["hidden_size"] == 768
    assert summary["intermediate_size"] == 3072
    assert summary["vocab_size"] == 30522
    assert summary["max_position_embeddings"] == 512
    assert summary["type_vocab_size"] == 2
    assert summary["num_labels"] == 2

    params = estimate_parameter_count(hf_cfg, num_labels=2)
    assert params["encoder_total"] == 109_482_240
    assert params["total_for_sequence_classification"] == 109_483_778


def test_validate_bert_experiment_config_rejects_invalid() -> None:
    valid = load_bert_experiment_config()

    bad_len = copy.deepcopy(valid)
    bad_len["max_length"] = 1024
    with pytest.raises(ValueError, match="max_length"):
        validate_bert_experiment_config(bad_len)

    bad_labels = copy.deepcopy(valid)
    bad_labels["num_labels"] = 1
    with pytest.raises(ValueError, match="num_labels"):
        validate_bert_experiment_config(bad_labels)

    bad_lr = copy.deepcopy(valid)
    bad_lr["learning_rate"] = -1e-5
    with pytest.raises(ValueError, match="learning_rate"):
        validate_bert_experiment_config(bad_lr)

    bad_missing = copy.deepcopy(valid)
    del bad_missing["model_name"]
    with pytest.raises(ValueError, match="Missing required"):
        validate_bert_experiment_config(bad_missing)


def test_validate_bert_base_config_rejects_mismatch() -> None:
    hf_cfg = load_pretrained_bert_config(DEFAULT_BERT_MODEL_NAME, num_labels=2)
    bad_cfg = copy.deepcopy(hf_cfg)
    bad_cfg.hidden_size = 512
    with pytest.raises(ValueError, match="hidden_size"):
        validate_bert_base_config(bad_cfg)


def test_load_pretrained_bert_config_invalid_name_raises() -> None:
    with pytest.raises(ValueError, match="non-empty string"):
        load_pretrained_bert_config("")
    with pytest.raises(RuntimeError, match="Failed to load Hugging Face AutoConfig"):
        load_pretrained_bert_config("nonexistent-model-xyz-12345", local_files_only=True)
