"""Unit tests for IMDbBertDataset and BertDataCollator."""

import pytest
import torch

from src.models.bert.dataset import BertDataCollator, IMDbBertDataset, move_batch_to_device
from src.models.bert.tokenization import load_tokenization_config
from src.models.bert.tokenizer_analysis import load_bert_tokenizer


@pytest.fixture(scope="module")
def bert_tokenizer():
    model_name, _ = load_tokenization_config()
    return load_bert_tokenizer(model_name=model_name)


def test_dataset_init_length_getitem_and_dtypes(bert_tokenizer) -> None:
    texts = ["Great movie!", "Terrible waste of time and very boring."]
    labels = [1, 0]
    ds = IMDbBertDataset(texts, labels, tokenizer=bert_tokenizer, max_length=256)

    assert len(ds) == 2
    sample = ds[0]
    assert set(sample.keys()) == {"input_ids", "attention_mask", "token_type_ids", "labels"}
    for key in ("input_ids", "attention_mask", "token_type_ids", "labels"):
        assert sample[key].dtype == torch.long
    assert int(sample["labels"].item()) == 1
    assert int(ds[1]["labels"].item()) == 0
    assert sample["input_ids"][0].item() == bert_tokenizer.cls_token_id
    assert sample["input_ids"][-1].item() == bert_tokenizer.sep_token_id


def test_dataset_truncation_never_exceeds_256(bert_tokenizer) -> None:
    long_text = " ".join(["wonderful"] * 400)
    ds = IMDbBertDataset([long_text], [1], tokenizer=bert_tokenizer, max_length=256)
    assert ds.observed_max_length == 256
    assert ds[0]["input_ids"].size(0) == 256


def test_dataset_invalid_inputs(bert_tokenizer) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        IMDbBertDataset([], [], tokenizer=bert_tokenizer)
    with pytest.raises(ValueError, match="same length"):
        IMDbBertDataset(["a", "b"], [1], tokenizer=bert_tokenizer)
    with pytest.raises(ValueError, match="invalid"):
        IMDbBertDataset(["a"], [2], tokenizer=bert_tokenizer)
    with pytest.raises(TypeError, match="must be a string"):
        IMDbBertDataset([123], [0], tokenizer=bert_tokenizer)  # type: ignore[list-item]


def test_collator_dynamic_padding_and_attention_mask() -> None:
    pad_id = 0
    collator = BertDataCollator(pad_token_id=pad_id, max_length=256, padding_mode="dynamic")
    # Synthetic lengths matching prompt example: 71, 120, 200 -> padded shape [3, 200]
    features = [
        {
            "input_ids": torch.full((L,), 5, dtype=torch.long),
            "attention_mask": torch.ones(L, dtype=torch.long),
            "token_type_ids": torch.zeros(L, dtype=torch.long),
            "labels": torch.tensor(idx % 2, dtype=torch.long),
        }
        for idx, L in enumerate((71, 120, 200))
    ]
    batch = collator(features)
    assert batch["input_ids"].shape == (3, 200)
    assert batch["attention_mask"].shape == (3, 200)
    assert batch["token_type_ids"].shape == (3, 200)
    assert batch["labels"].shape == (3,)
    assert batch["labels"].tolist() == [0, 1, 0]

    # Verify padded positions have pad_token_id and attention_mask == 0
    assert torch.all(batch["input_ids"][0, 71:] == pad_id)
    assert torch.all(batch["attention_mask"][0, 71:] == 0)
    assert torch.all(batch["attention_mask"][0, :71] == 1)
    assert torch.all(batch["attention_mask"][2, :] == 1)


def test_collator_fixed_padding_mode() -> None:
    collator = BertDataCollator(pad_token_id=0, max_length=256, padding_mode="max_length")
    features = [
        {
            "input_ids": torch.tensor([101, 2000, 102], dtype=torch.long),
            "attention_mask": torch.tensor([1, 1, 1], dtype=torch.long),
            "token_type_ids": torch.tensor([0, 0, 0], dtype=torch.long),
            "labels": torch.tensor(1, dtype=torch.long),
        }
    ]
    batch = collator(features)
    assert batch["input_ids"].shape == (1, 256)
    assert int(batch["attention_mask"].sum().item()) == 3


def test_move_batch_to_cpu_and_mps_if_available() -> None:
    batch = {
        "input_ids": torch.tensor([[101, 2000, 102]], dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
        "token_type_ids": torch.tensor([[0, 0, 0]], dtype=torch.long),
        "labels": torch.tensor([1], dtype=torch.long),
    }
    cpu_batch = move_batch_to_device(batch, "cpu")
    assert all(t.device.type == "cpu" for t in cpu_batch.values())

    if torch.backends.mps.is_available():
        mps_batch = move_batch_to_device(batch, "mps")
        assert all(t.device.type == "mps" for t in mps_batch.values())
