"""Unit tests for the BERT training and validation engine.

Uses a tiny local ``BertConfig`` and synthetic DataLoaders only — NEVER
downloads pretrained weights or runs full IMDb training.
"""

from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, BertConfig

from src.models.bert.trainer import (
    BertTrainer,
    calculate_training_steps,
    create_optimizer_and_scheduler,
    evaluate_one_epoch,
    export_history,
    train_one_epoch,
)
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
    )
    return AutoModelForSequenceClassification.from_config(cfg)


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


def test_calculate_training_steps_and_warmup() -> None:
    total, warmup = calculate_training_steps(
        num_batches_per_epoch=1239,
        num_epochs=3,
        gradient_accumulation_steps=1,
        warmup_ratio=0.1,
    )
    assert total == 3717
    assert warmup == 371

    total_acc, warmup_acc = calculate_training_steps(10, 2, gradient_accumulation_steps=4, warmup_ratio=0.2)
    assert total_acc == 6  # ceil(10/4) * 2
    assert warmup_acc == 1


def test_create_optimizer_and_scheduler() -> None:
    model = _tiny_model()
    opt, sched, info = create_optimizer_and_scheduler(
        model, total_steps=10, warmup_steps=2, learning_rate=2e-5, weight_decay=0.01
    )
    assert info["optimizer"] == "AdamW"
    assert info["total_steps"] == 10
    assert info["warmup_steps"] == 2
    assert opt.param_groups[0]["weight_decay"] == pytest.approx(0.01)
    assert opt.param_groups[1]["weight_decay"] == pytest.approx(0.0)
    assert sched is not None


def test_train_and_eval_one_epoch_cpu_and_mode_transitions() -> None:
    model = _tiny_model()
    tr_loader = _synthetic_loader(n_samples=8, batch_size=4)
    va_loader = _synthetic_loader(n_samples=6, batch_size=3, seed=99)
    opt, sched, _ = create_optimizer_and_scheduler(model, total_steps=2, warmup_steps=1, learning_rate=1e-3)

    tr_res = train_one_epoch(model, tr_loader, opt, sched, device="cpu", max_grad_norm=1.0)
    assert model.training is True
    assert tr_res["train_loss"] > 0.0
    assert tr_res["optimizer_steps"] == 2
    assert tr_res["samples_seen"] == 8

    va_res = evaluate_one_epoch(model, va_loader, device="cpu")
    assert model.training is False
    assert va_res["val_loss"] > 0.0
    assert va_res["samples_seen"] == 6
    for k in ("val_accuracy", "val_precision", "val_recall", "val_f1", "val_roc_auc"):
        assert 0.0 <= va_res[k] <= 1.0


def test_trainer_fit_history_and_export(tmp_path: Path) -> None:
    model = _tiny_model()
    tr_loader = _synthetic_loader(n_samples=8, batch_size=4)
    va_loader = _synthetic_loader(n_samples=6, batch_size=3, seed=7)

    trainer = BertTrainer(
        model=model,
        train_loader=tr_loader,
        val_loader=va_loader,
        device="cpu",
        num_epochs=2,
        learning_rate=1e-3,
    )
    history = trainer.fit()
    assert len(history) == 2
    assert trainer.best_epoch in (1, 2)
    expected_keys = {
        "epoch",
        "train_loss",
        "val_loss",
        "val_accuracy",
        "val_precision",
        "val_recall",
        "val_f1",
        "val_roc_auc",
        "learning_rate",
        "train_duration_sec",
        "val_duration_sec",
    }
    assert expected_keys.issubset(history[0].keys())

    json_path = export_history(history, tmp_path / "hist.json")
    csv_path = export_history(history, tmp_path / "hist.csv")
    assert json_path.is_file() and csv_path.is_file()


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError, match="num_batches_per_epoch"):
        calculate_training_steps(0, 3)
    with pytest.raises(ValueError, match="warmup_ratio"):
        calculate_training_steps(10, 2, warmup_ratio=1.5)
    model = _tiny_model()
    with pytest.raises(ValueError, match="learning_rate"):
        create_optimizer_and_scheduler(model, 10, 1, learning_rate=-1.0)
