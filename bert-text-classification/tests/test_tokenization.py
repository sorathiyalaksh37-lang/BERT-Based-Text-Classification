"""Unit tests for the reusable BERT tokenization pipeline."""

import subprocess
import sys

import pytest

import src.models.bert as bert_pkg
from src.models.bert.tokenization import (
    load_tokenization_config,
    tokenize_batch,
    tokenize_review,
    validate_labels,
    validate_tokenized_outputs,
)
from src.models.bert.tokenizer_analysis import load_bert_tokenizer


@pytest.fixture(scope="module")
def tokenizer_and_cfg():
    model_name, max_length = load_tokenization_config()
    tokenizer = load_bert_tokenizer(model_name=model_name)
    return tokenizer, model_name, max_length


def test_config_and_tokenizer_init(tokenizer_and_cfg) -> None:
    tokenizer, model_name, max_length = tokenizer_and_cfg
    assert model_name == "bert-base-uncased"
    assert max_length == 256
    assert tokenizer.vocab_size == 30522


def test_single_review_tokenization_and_keys(tokenizer_and_cfg) -> None:
    tokenizer, _, max_length = tokenizer_and_cfg
    enc = tokenize_review("An amazing film! I loved it.", tokenizer=tokenizer, max_length=max_length)
    assert set(enc.keys()) == {"input_ids", "attention_mask", "token_type_ids"}
    assert len(enc["input_ids"]) == len(enc["attention_mask"]) == len(enc["token_type_ids"])
    assert enc["input_ids"][0] == tokenizer.cls_token_id
    assert enc["input_ids"][-1] == tokenizer.sep_token_id
    assert all(m == 1 for m in enc["attention_mask"])
    assert all(t == 0 for t in enc["token_type_ids"])


def test_batch_tokenization_dynamic_padding(tokenizer_and_cfg) -> None:
    tokenizer, _, max_length = tokenizer_and_cfg
    texts = ["Short movie.", "A much longer and much more detailed positive movie review."]
    enc = tokenize_batch(texts, tokenizer=tokenizer, max_length=max_length, padding="dynamic")

    len0 = len(enc["input_ids"][0])
    len1 = len(enc["input_ids"][1])
    assert len0 == len1 < max_length
    # First (shorter) review should have trailing PAD tokens with mask=0
    assert tokenizer.pad_token_id in enc["input_ids"][0]
    for tid, m in zip(enc["input_ids"][0], enc["attention_mask"][0]):
        assert (tid == tokenizer.pad_token_id and m == 0) or (tid != tokenizer.pad_token_id and m == 1)


def test_batch_tokenization_no_padding(tokenizer_and_cfg) -> None:
    tokenizer, _, max_length = tokenizer_and_cfg
    texts = ["Short.", "This is a noticeably longer movie review with more words."]
    enc = tokenize_batch(texts, tokenizer=tokenizer, max_length=max_length, padding="none")
    assert len(enc["input_ids"][0]) < len(enc["input_ids"][1])
    assert tokenizer.pad_token_id not in enc["input_ids"][0]


def test_fixed_length_padding(tokenizer_and_cfg) -> None:
    tokenizer, _, max_length = tokenizer_and_cfg
    enc_single = tokenize_review("Great film!", tokenizer=tokenizer, max_length=max_length, padding="max_length")
    assert len(enc_single["input_ids"]) == max_length
    assert sum(enc_single["attention_mask"]) < max_length

    enc_batch = tokenize_batch(["Good.", "Bad movie."], tokenizer=tokenizer, max_length=max_length, padding="max_length")
    assert len(enc_batch["input_ids"][0]) == max_length
    assert len(enc_batch["input_ids"][1]) == max_length


def test_truncation_at_256(tokenizer_and_cfg) -> None:
    tokenizer, _, max_length = tokenizer_and_cfg
    long_text = " ".join(["fantastic"] * 400)
    enc = tokenize_review(long_text, tokenizer=tokenizer, max_length=max_length)
    assert len(enc["input_ids"]) == max_length
    assert enc["input_ids"][0] == tokenizer.cls_token_id
    assert enc["input_ids"][-1] == tokenizer.sep_token_id
    assert all(m == 1 for m in enc["attention_mask"])


def test_empty_string_handling(tokenizer_and_cfg) -> None:
    tokenizer, _, max_length = tokenizer_and_cfg
    enc = tokenize_review("", tokenizer=tokenizer, max_length=max_length)
    assert enc["input_ids"] == [tokenizer.cls_token_id, tokenizer.sep_token_id]
    assert enc["attention_mask"] == [1, 1]
    assert enc["token_type_ids"] == [0, 0]


def test_invalid_inputs_raise(tokenizer_and_cfg) -> None:
    tokenizer, _, max_length = tokenizer_and_cfg
    with pytest.raises(TypeError, match="must be a string"):
        tokenize_review(123, tokenizer=tokenizer, max_length=max_length)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must not be empty"):
        tokenize_batch([], tokenizer=tokenizer, max_length=max_length)
    with pytest.raises(TypeError, match="must be a string"):
        tokenize_batch(["ok", 99], tokenizer=tokenizer, max_length=max_length)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="Invalid padding mode"):
        tokenize_review("ok", tokenizer=tokenizer, max_length=max_length, padding="invalid")


def test_validate_rejects_invalid_token_id_and_mask(tokenizer_and_cfg) -> None:
    tokenizer, _, max_length = tokenizer_and_cfg
    bad_id = {
        "input_ids": [tokenizer.cls_token_id, 999999, tokenizer.sep_token_id],
        "attention_mask": [1, 1, 1],
        "token_type_ids": [0, 0, 0],
    }
    with pytest.raises(ValueError, match="invalid token ID"):
        validate_tokenized_outputs(bad_id, tokenizer, max_length=max_length)

    bad_mask = {
        "input_ids": [tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id],
        "attention_mask": [1, 1, 1],
        "token_type_ids": [0, 0, 0],
    }
    with pytest.raises(ValueError, match="PAD token"):
        validate_tokenized_outputs(bad_mask, tokenizer, max_length=max_length)

    bad_len = {
        "input_ids": [tokenizer.cls_token_id, tokenizer.sep_token_id],
        "attention_mask": [1],
        "token_type_ids": [0, 0],
    }
    with pytest.raises(ValueError, match="length mismatch"):
        validate_tokenized_outputs(bad_len, tokenizer, max_length=max_length)


def test_label_validation_compatibility() -> None:
    assert validate_labels([0, 1, 0, 1]) == [0, 1, 0, 1]
    with pytest.raises(ValueError, match="invalid"):
        validate_labels([0, 2])
    with pytest.raises(TypeError, match="sequence of integers"):
        validate_labels("01")  # type: ignore[arg-type]


def test_package_exports_and_no_runpy_warning() -> None:
    assert hasattr(bert_pkg, "tokenize_review")
    assert hasattr(bert_pkg, "tokenize_batch")
    assert hasattr(bert_pkg, "load_bert_tokenizer")
    assert hasattr(bert_pkg, "load_bert_experiment_config")

    check = subprocess.run(
        [
            sys.executable,
            "-W",
            "error::RuntimeWarning",
            "-c",
            "import runpy; "
            "runpy._get_module_details('src.models.bert.tokenizer_analysis'); "
            "runpy._get_module_details('src.models.bert.tokenization')",
        ],
        capture_output=True,
        text=True,
    )
    assert check.returncode == 0, check.stderr
