"""Lightweight unit tests for BERT sequence-classification model utilities.

Uses a tiny local ``BertConfig`` instead of downloading pretrained weights.
"""

import pytest
import torch
from transformers import AutoModelForSequenceClassification, BertConfig

from src.models.bert.model import (
    ID2LABEL,
    LABEL2ID,
    count_parameters,
    get_model_summary,
    load_bert_classifier,
    run_forward_smoke_test,
)
from src.utils.reproducibility import set_seed


def _tiny_bert_config() -> BertConfig:
    return BertConfig(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
        num_labels=2,
        id2label=dict(ID2LABEL),
        label2id=dict(LABEL2ID),
    )


def _tiny_model(seed: int = 42):
    set_seed(seed)
    return AutoModelForSequenceClassification.from_config(_tiny_bert_config())


def test_model_config_and_label_mapping() -> None:
    model = _tiny_model()
    summary = get_model_summary(model)
    assert summary["num_labels"] == 2
    assert summary["id2label"] == {0: "NEGATIVE", 1: "POSITIVE"}
    assert summary["label2id"] == {"NEGATIVE": 0, "POSITIVE": 1}
    assert summary["model_type"] == "bert"


def test_parameter_counts_and_all_trainable() -> None:
    model = _tiny_model()
    counts = count_parameters(model)
    assert counts["total"] > 0
    assert counts["trainable"] == counts["total"]
    assert counts["non_trainable"] == 0
    assert counts["encoder"] > 0
    assert counts["classifier_head"] == 32 * 2 + 2

    # Freeze one parameter and verify non_trainable updates
    next(model.bert.parameters()).requires_grad = False
    counts_frozen = count_parameters(model)
    assert counts_frozen["non_trainable"] > 0
    assert counts_frozen["trainable"] + counts_frozen["non_trainable"] == counts_frozen["total"]


def test_forward_smoke_test_cpu_and_mps_if_available() -> None:
    model = _tiny_model()
    batch = {
        "input_ids": torch.tensor([[1, 5, 6, 2], [1, 7, 8, 0]], dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.long),
        "token_type_ids": torch.zeros((2, 4), dtype=torch.long),
        "labels": torch.tensor([1, 0], dtype=torch.long),
    }

    res_cpu = run_forward_smoke_test(model, batch, device="cpu", n_samples=2, restore_train_mode=True)
    assert res_cpu["logits_shape"] == (2, 2)
    assert res_cpu["all_finite"] is True
    assert res_cpu["logits_device"] == "cpu"
    assert res_cpu["final_training_mode"] is True

    if torch.backends.mps.is_available():
        model.to("mps")
        res_mps = run_forward_smoke_test(model, batch, device="mps", n_samples=2, restore_train_mode=True)
        assert res_mps["logits_shape"] == (2, 2)
        assert res_mps["all_finite"] is True
        assert res_mps["logits_device"].startswith("mps")


def test_reproducible_classification_head_initialization() -> None:
    m1 = _tiny_model(seed=42)
    m2 = _tiny_model(seed=42)
    assert torch.equal(m1.classifier.weight, m2.classifier.weight)
    assert torch.equal(m1.classifier.bias, m2.classifier.bias)


def test_load_bert_classifier_invalid_settings() -> None:
    with pytest.raises(ValueError, match="num_labels=2"):
        load_bert_classifier(num_labels=3)
    with pytest.raises(ValueError, match="non-empty string"):
        load_bert_classifier(model_name="")
    with pytest.raises(RuntimeError, match="Failed to load"):
        load_bert_classifier(model_name="nonexistent-bert-xyz-999", local_files_only=True)
