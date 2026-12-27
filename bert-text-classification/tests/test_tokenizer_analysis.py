"""Unit tests for BERT WordPiece tokenizer analysis utilities."""

import numpy as np
import pytest

from src.models.bert.bert_config import load_bert_experiment_config, load_pretrained_bert_config
from src.models.bert.tokenizer_analysis import (
    compute_length_distribution_stats,
    compute_token_lengths,
    compute_truncation_impact,
    inspect_tokenizer_details,
    load_bert_tokenizer,
)


@pytest.fixture(scope="module")
def bert_tokenizer():
    cfg = load_bert_experiment_config()
    return load_bert_tokenizer(cfg["model_name"])


def test_tokenizer_loads_and_matches_config_vocab(bert_tokenizer) -> None:
    cfg = load_bert_experiment_config()
    hf_cfg = load_pretrained_bert_config(cfg["model_name"], num_labels=cfg["num_labels"])
    details = inspect_tokenizer_details(bert_tokenizer)

    assert details["vocab_size"] == hf_cfg.vocab_size == 30522
    assert details["is_fast"] is True
    assert details["model_max_length"] == 512

    st = details["special_tokens"]
    for key in ("cls_token", "sep_token", "pad_token", "unk_token", "mask_token"):
        assert st[key]["token"] is not None
        assert isinstance(st[key]["id"], int) and st[key]["id"] >= 0


def test_tokenization_includes_special_tokens(bert_tokenizer) -> None:
    text = "Great movie!"
    encoded = bert_tokenizer(text, add_special_tokens=True)
    ids = encoded["input_ids"]
    assert ids[0] == bert_tokenizer.cls_token_id
    assert ids[-1] == bert_tokenizer.sep_token_id

    len_with = compute_token_lengths([text], bert_tokenizer, add_special_tokens=True)
    len_without = compute_token_lengths([text], bert_tokenizer, add_special_tokens=False)
    assert len_with[0] == len_without[0] + 2


def test_truncation_statistics_on_synthetic_lengths() -> None:
    lengths = np.array([100, 200, 256, 300, 500])
    stats = compute_length_distribution_stats(lengths, thresholds=(128, 256, 384, 512))
    assert stats["count"] == 5
    assert stats["min"] == 100
    assert stats["max"] == 500
    assert stats["exceeding"]["gt_256"]["count"] == 2
    assert stats["exceeding"]["gt_256"]["percentage"] == pytest.approx(40.0)

    trunc = compute_truncation_impact(lengths, max_length=256)
    assert trunc["truncated_count"] == 2
    assert trunc["truncated_percentage"] == pytest.approx(40.0)
    assert trunc["avg_tokens_removed_among_truncated"] == pytest.approx((44 + 244) / 2)
    assert trunc["max_tokens_removed"] == 244
    assert trunc["total_original_tokens"] == 1356
    assert trunc["total_retained_tokens"] == 100 + 200 + 256 + 256 + 256


def test_invalid_and_empty_inputs(bert_tokenizer) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        compute_token_lengths([], bert_tokenizer)
    with pytest.raises(TypeError, match="sequence of strings"):
        compute_token_lengths(123, bert_tokenizer)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be a string"):
        compute_token_lengths(["ok", 123], bert_tokenizer)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="positive integer"):
        compute_truncation_impact([10, 20], max_length=0)
