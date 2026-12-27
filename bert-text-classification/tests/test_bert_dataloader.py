"""Unit tests for the reproducible BERT DataLoader factory."""

from pathlib import Path

import pandas as pd
import pytest
import torch

from src.models.bert.data_loader import create_bert_dataloaders
from src.models.bert.tokenization import load_tokenization_config
from src.models.bert.tokenizer_analysis import load_bert_tokenizer


@pytest.fixture(scope="module")
def bert_tokenizer():
    model_name, _ = load_tokenization_config()
    return load_bert_tokenizer(model_name=model_name)


def _write_synthetic_parquets(tmp_path: Path) -> tuple[Path, Path]:
    train_df = pd.DataFrame(
        {
            "review": [f"Training review number {i} " + ("great " * (i + 1)) for i in range(10)],
            "sentiment": [i % 2 for i in range(10)],
            "file_path": [f"tr_{i}.txt" for i in range(10)],
        }
    )
    val_df = pd.DataFrame(
        {
            "review": [f"Validation review {i} " + ("bad " * (i + 1)) for i in range(5)],
            "sentiment": [i % 2 for i in range(5)],
            "file_path": [f"va_{i}.txt" for i in range(5)],
        }
    )
    tr_path = tmp_path / "train.parquet"
    va_path = tmp_path / "val.parquet"
    train_df.to_parquet(tr_path, index=False)
    val_df.to_parquet(va_path, index=False)
    return tr_path, va_path


def test_dataloaders_partial_batch_and_val_no_shuffle(tmp_path: Path, bert_tokenizer) -> None:
    tr_path, va_path = _write_synthetic_parquets(tmp_path)
    tr_loader, va_loader, meta = create_bert_dataloaders(
        train_path=tr_path,
        val_path=va_path,
        tokenizer=bert_tokenizer,
        batch_size=4,
        max_length=256,
        random_seed=42,
    )

    assert meta["train_size"] == 10
    assert meta["val_size"] == 5
    assert meta["train_batches"] == 3  # 4 + 4 + 2 (drop_last=False)
    assert meta["val_batches"] == 2    # 4 + 1 (drop_last=False)

    tr_sizes = [b["input_ids"].size(0) for b in tr_loader]
    va_sizes = [b["input_ids"].size(0) for b in va_loader]
    assert tr_sizes == [4, 4, 2]
    assert va_sizes == [4, 1]

    # Validation order must be deterministic and unshuffled (labels [0, 1, 0, 1, 0])
    va_labels = torch.cat([b["labels"] for b in va_loader]).tolist()
    assert va_labels == [0, 1, 0, 1, 0]


def test_train_dataloader_reproducible_shuffle_with_seed_42(tmp_path: Path, bert_tokenizer) -> None:
    tr_path, va_path = _write_synthetic_parquets(tmp_path)
    tr1, _, _ = create_bert_dataloaders(
        train_path=tr_path,
        val_path=va_path,
        tokenizer=bert_tokenizer,
        batch_size=4,
        random_seed=42,
    )
    tr2, _, _ = create_bert_dataloaders(
        train_path=tr_path,
        val_path=va_path,
        tokenizer=bert_tokenizer,
        batch_size=4,
        random_seed=42,
    )

    labels1 = torch.cat([b["labels"] for b in tr1]).tolist()
    labels2 = torch.cat([b["labels"] for b in tr2]).tolist()
    assert labels1 == labels2
    # Confirm shuffle actually reordered the alternating [0,1,0,1,...] input
    assert labels1 != [i % 2 for i in range(10)]
