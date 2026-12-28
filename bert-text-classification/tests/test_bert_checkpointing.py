"""Automated unit tests for BERT best-model checkpoint saving and reloading.

Uses a tiny local ``BertConfig`` and a lightweight ``BertTokenizerFast`` vocab
file in ``tmp_path`` — NEVER downloads pretrained weights, NEVER runs full IMDb
training, and NEVER accesses test datasets.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, BertConfig, BertTokenizer

from src.models.bert.checkpointing import (
    METADATA_FILENAME,
    load_best_checkpoint,
    save_best_checkpoint,
)
from src.models.bert.trainer import BertTrainer
from src.utils.reproducibility import set_seed


def _tiny_model(seed: int = 42):
    set_seed(seed)
    cfg = BertConfig(
        vocab_size=64,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=32,
        num_labels=2,
        id2label={0: "NEGATIVE", 1: "POSITIVE"},
        label2id={"NEGATIVE": 0, "POSITIVE": 1},
    )
    return AutoModelForSequenceClassification.from_config(cfg)


def _tiny_tokenizer(tmp_path: Path) -> BertTokenizer:
    vocab_tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "great", "bad", "movie", "not", "good"]
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("\n".join(vocab_tokens) + "\n", encoding="utf-8")
    return BertTokenizer(vocab_file=str(vocab_file))


def _synthetic_loader(n_samples: int = 8, seq_len: int = 8, batch_size: int = 4, seed: int = 42) -> DataLoader:
    gen = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(1, 60, (n_samples, seq_len), generator=gen, dtype=torch.long)
    attention_mask = torch.ones((n_samples, seq_len), dtype=torch.long)
    token_type_ids = torch.zeros((n_samples, seq_len), dtype=torch.long)
    labels = torch.tensor([i % 2 for i in range(n_samples)], dtype=torch.long)

    ds = TensorDataset(input_ids, attention_mask, token_type_ids, labels)

    def collate(items):
        return {
            "input_ids": torch.stack([x[0] for x in items]),
            "attention_mask": torch.stack([x[1] for x in items]),
            "token_type_ids": torch.stack([x[2] for x in items]),
            "labels": torch.stack([x[3] for x in items]),
        }

    return DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)


def test_save_and_reload_best_checkpoint(tmp_path: Path) -> None:
    model = _tiny_model(seed=42)
    tokenizer = _tiny_tokenizer(tmp_path)
    ckpt_dir = tmp_path / "best_ckpt"

    meta_path = save_best_checkpoint(
        model=model,
        tokenizer=tokenizer,
        checkpoint_dir=ckpt_dir,
        epoch=3,
        metric_name="val_f1",
        metric_value=0.913615,
        extra_metadata={"note": "unit_test"},
    )

    assert meta_path.is_file()
    assert meta_path.name == METADATA_FILENAME
    assert (ckpt_dir / "config.json").is_file()
    assert (ckpt_dir / "tokenizer_config.json").is_file()
    assert (ckpt_dir / "vocab.txt").is_file()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["best_epoch"] == 3
    assert meta["selection_metric"] == "val_f1"
    assert meta["best_metric_value"] == pytest.approx(0.913615)
    assert meta["num_labels"] == 2
    assert meta["extra"] == {"note": "unit_test"}

    # Reload and verify identical logits on a dummy input
    reloaded_model, reloaded_tok, reloaded_meta = load_best_checkpoint(ckpt_dir, device="cpu")
    assert reloaded_meta["best_epoch"] == 3
    assert reloaded_tok.vocab_size == tokenizer.vocab_size
    assert reloaded_model.training is False

    dummy_ids = torch.tensor([[2, 5, 7, 3]], dtype=torch.long)
    dummy_mask = torch.ones_like(dummy_ids)
    model.eval()
    with torch.inference_mode():
        orig_logits = model(input_ids=dummy_ids, attention_mask=dummy_mask).logits
        reloaded_logits = reloaded_model(input_ids=dummy_ids, attention_mask=dummy_mask).logits
    assert torch.allclose(orig_logits, reloaded_logits, atol=1e-6)


def test_save_checkpoint_validation_errors(tmp_path: Path) -> None:
    model = _tiny_model()
    tokenizer = _tiny_tokenizer(tmp_path)
    with pytest.raises(ValueError, match="epoch must be >= 1"):
        save_best_checkpoint(model, tokenizer, tmp_path / "bad", epoch=0, metric_name="val_f1", metric_value=0.5)
    with pytest.raises(ValueError, match="metric_name"):
        save_best_checkpoint(model, tokenizer, tmp_path / "bad", epoch=1, metric_name="", metric_value=0.5)
    with pytest.raises(FileNotFoundError, match="Checkpoint directory not found"):
        load_best_checkpoint(tmp_path / "nonexistent")


def test_trainer_saves_checkpoint_only_on_f1_improvement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = _tiny_model()
    tokenizer = _tiny_tokenizer(tmp_path)
    tr_loader = _synthetic_loader(n_samples=8, batch_size=4)
    va_loader = _synthetic_loader(n_samples=4, batch_size=2, seed=7)
    ckpt_dir = tmp_path / "trainer_ckpt"

    # Simulate epoch val_f1 scores: 0.70 -> 0.85 (best) -> 0.80 (worse, must NOT overwrite)
    fake_f1s = iter([0.70, 0.85, 0.80])

    def fake_eval(*args, **kwargs):
        f1 = next(fake_f1s)
        return {
            "val_loss": 0.4,
            "val_accuracy": f1,
            "val_precision": f1,
            "val_recall": f1,
            "val_f1": f1,
            "val_roc_auc": 0.9,
            "val_duration_sec": 0.1,
            "confusion_matrix": [[1, 1], [1, 1]],
            "classification_report": {},
            "samples_seen": 4,
        }

    import src.models.bert.trainer as trainer_mod

    monkeypatch.setattr(trainer_mod, "evaluate_one_epoch", fake_eval)

    trainer = BertTrainer(
        model=model,
        train_loader=tr_loader,
        val_loader=va_loader,
        device="cpu",
        num_epochs=3,
        learning_rate=1e-3,
        tokenizer=tokenizer,
        checkpoint_dir=ckpt_dir,
        save_checkpoint=True,
    )
    history = trainer.fit()

    assert len(history) == 3
    assert trainer.best_epoch == 2
    assert trainer.best_score == pytest.approx(0.85)
    assert trainer.best_checkpoint_meta_path is not None

    meta = json.loads(Path(trainer.best_checkpoint_meta_path).read_text(encoding="utf-8"))
    assert meta["best_epoch"] == 2
    assert meta["best_metric_value"] == pytest.approx(0.85)


def test_trainer_requires_tokenizer_and_dir_when_saving() -> None:
    model = _tiny_model()
    tr_loader = _synthetic_loader(n_samples=4, batch_size=2)
    va_loader = _synthetic_loader(n_samples=4, batch_size=2, seed=7)
    with pytest.raises(ValueError, match="tokenizer and checkpoint_dir"):
        BertTrainer(model=model, train_loader=tr_loader, val_loader=va_loader, device="cpu", save_checkpoint=True)
