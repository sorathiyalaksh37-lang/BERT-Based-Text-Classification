"""Reusable BERT training and validation engine (float32, Apple Silicon MPS safe).

Reuses:
    - ``src.models.bert.bert_config.load_bert_experiment_config``
    - ``src.models.bert.dataset.move_batch_to_device``
    - ``src.evaluation.classification_metrics.compute_binary_metrics``
    - ``src.utils.reproducibility.get_device``

Does NOT execute full IMDb training, save model checkpoints (Step 6.5), or
access either test dataset.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import PreTrainedModel, PreTrainedTokenizerBase, get_linear_schedule_with_warmup

from src.config.settings import DEFAULT_CONFIG_PATH, POSITIVE_LABEL
from src.evaluation.classification_metrics import compute_binary_metrics
from src.models.bert.bert_config import load_bert_experiment_config
from src.models.bert.checkpointing import save_best_checkpoint
from src.models.bert.dataset import move_batch_to_device
from src.utils.reproducibility import get_device

NO_DECAY_KEYWORDS: tuple[str, ...] = ("bias", "LayerNorm.weight", "LayerNorm.bias")


def calculate_training_steps(
    num_batches_per_epoch: int,
    num_epochs: int,
    gradient_accumulation_steps: int = 1,
    warmup_ratio: float = 0.1,
) -> tuple[int, int]:
    """Calculate total optimizer steps and warmup steps for linear scheduling.

    Returns:
        ``(total_steps, warmup_steps)``
    """
    if num_batches_per_epoch < 1:
        raise ValueError(f"num_batches_per_epoch must be >= 1, got {num_batches_per_epoch}")
    if num_epochs < 1:
        raise ValueError(f"num_epochs must be >= 1, got {num_epochs}")
    if gradient_accumulation_steps < 1:
        raise ValueError(
            f"gradient_accumulation_steps must be >= 1, got {gradient_accumulation_steps}"
        )
    if not (0.0 <= warmup_ratio <= 1.0):
        raise ValueError(f"warmup_ratio must be in [0.0, 1.0], got {warmup_ratio}")

    steps_per_epoch = math.ceil(num_batches_per_epoch / gradient_accumulation_steps)
    total_steps = steps_per_epoch * num_epochs
    warmup_steps = int(total_steps * warmup_ratio)
    return int(total_steps), int(warmup_steps)


def create_optimizer_and_scheduler(
    model: PreTrainedModel,
    total_steps: int,
    warmup_steps: int,
    learning_rate: float = 2e-5,
    weight_decay: float = 0.01,
) -> tuple[AdamW, torch.optim.lr_scheduler.LambdaLR, dict[str, Any]]:
    """Initialize AdamW (excluding bias/LayerNorm from decay) and linear warmup scheduler."""
    if total_steps < 1:
        raise ValueError(f"total_steps must be >= 1, got {total_steps}")
    if not (0 <= warmup_steps <= total_steps):
        raise ValueError(f"warmup_steps must be in [0, {total_steps}], got {warmup_steps}")
    if learning_rate <= 0.0:
        raise ValueError(f"learning_rate must be > 0, got {learning_rate}")
    if weight_decay < 0.0:
        raise ValueError(f"weight_decay must be >= 0, got {weight_decay}")

    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(nd in name for nd in NO_DECAY_KEYWORDS):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    optimizer = AdamW(param_groups, lr=learning_rate)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    info = {
        "optimizer": "AdamW",
        "lr_scheduler": "linear_with_warmup",
        "learning_rate": float(learning_rate),
        "weight_decay": float(weight_decay),
        "total_steps": int(total_steps),
        "warmup_steps": int(warmup_steps),
        "decay_param_tensors": len(decay_params),
        "no_decay_param_tensors": len(no_decay_params),
    }
    return optimizer, scheduler, info


def _extract_model_inputs(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        k: v
        for k, v in batch.items()
        if k in ("input_ids", "attention_mask", "token_type_ids", "labels")
    }


def train_one_epoch(
    model: PreTrainedModel,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    device: torch.device | str,
    max_grad_norm: float = 1.0,
    gradient_accumulation_steps: int = 1,
) -> dict[str, Any]:
    """Run exactly one training epoch in float32 with gradient clipping."""
    if len(dataloader) == 0:
        raise ValueError("Training dataloader must not be empty")
    if max_grad_norm <= 0.0:
        raise ValueError(f"max_grad_norm must be > 0, got {max_grad_norm}")
    if gradient_accumulation_steps < 1:
        raise ValueError(
            f"gradient_accumulation_steps must be >= 1, got {gradient_accumulation_steps}"
        )

    target_device = torch.device(device)
    model.train()
    optimizer.zero_grad()

    total_loss = 0.0
    total_samples = 0
    optimizer_steps = 0
    grad_norms: list[float] = []
    num_batches = len(dataloader)

    t0 = time.perf_counter()
    for step_idx, raw_batch in enumerate(dataloader, start=1):
        batch = move_batch_to_device(_extract_model_inputs(raw_batch), target_device)
        batch_size = int(batch["input_ids"].size(0))

        # Exact divisor for both full and incomplete final accumulation groups
        group_start = ((step_idx - 1) // gradient_accumulation_steps) * gradient_accumulation_steps + 1
        group_end = min(group_start + gradient_accumulation_steps - 1, num_batches)
        group_len = group_end - group_start + 1

        with torch.set_grad_enabled(True):
            outputs = model(**batch)
            raw_loss = outputs.loss
            if not torch.isfinite(raw_loss):
                raise ValueError(f"Non-finite training loss encountered at batch {step_idx}: {raw_loss.item()}")
            scaled_loss = raw_loss / group_len
            scaled_loss.backward()

        total_loss += float(raw_loss.detach().item()) * batch_size
        total_samples += batch_size

        should_step = (step_idx % gradient_accumulation_steps == 0) or (step_idx == num_batches)
        if should_step:
            norm = float(
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm).item()
            )
            grad_norms.append(norm)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            optimizer.zero_grad()
            optimizer_steps += 1

    duration_sec = time.perf_counter() - t0
    avg_loss = total_loss / total_samples
    current_lr = float(optimizer.param_groups[0]["lr"])

    return {
        "train_loss": float(avg_loss),
        "learning_rate": current_lr,
        "train_duration_sec": round(float(duration_sec), 4),
        "optimizer_steps": int(optimizer_steps),
        "max_raw_grad_norm": float(max(grad_norms)) if grad_norms else 0.0,
        "samples_seen": int(total_samples),
    }


def evaluate_one_epoch(
    model: PreTrainedModel,
    dataloader: DataLoader,
    device: torch.device | str,
    pos_label: int = POSITIVE_LABEL,
) -> dict[str, Any]:
    """Run one validation epoch using ``inference_mode`` and compute binary metrics."""
    if len(dataloader) == 0:
        raise ValueError("Validation dataloader must not be empty")

    target_device = torch.device(device)
    model.eval()

    total_loss = 0.0
    total_samples = 0
    all_labels: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_pos_probs: list[np.ndarray] = []

    t0 = time.perf_counter()
    with torch.inference_mode():
        for raw_batch in dataloader:
            batch = move_batch_to_device(_extract_model_inputs(raw_batch), target_device)
            batch_size = int(batch["input_ids"].size(0))

            outputs = model(**batch)
            loss = outputs.loss
            logits = outputs.logits

            if not torch.isfinite(loss) or not torch.isfinite(logits).all():
                raise ValueError("Non-finite loss or logits encountered during validation")

            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)

            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            all_labels.append(batch["labels"].detach().cpu().numpy())
            all_preds.append(preds.detach().cpu().numpy())
            all_pos_probs.append(probs[:, pos_label].detach().cpu().numpy())

    duration_sec = time.perf_counter() - t0
    avg_loss = total_loss / total_samples

    y_true = np.concatenate(all_labels, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)
    y_score = np.concatenate(all_pos_probs, axis=0)

    metrics = compute_binary_metrics(y_true, y_pred, y_score=y_score, pos_label=pos_label)

    return {
        "val_loss": float(avg_loss),
        "val_accuracy": float(metrics["accuracy"]),
        "val_precision": float(metrics["precision"]),
        "val_recall": float(metrics["recall"]),
        "val_f1": float(metrics["f1"]),
        "val_roc_auc": float(metrics["roc_auc"]) if metrics["roc_auc"] is not None else None,
        "val_duration_sec": round(float(duration_sec), 4),
        "confusion_matrix": metrics["confusion_matrix"],
        "classification_report": metrics["classification_report"],
        "samples_seen": int(total_samples),
    }


def export_history(history: list[dict[str, Any]], output_path: Path | str) -> Path:
    """Export epoch training history to JSON or CSV based on file extension."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".json":
        out.write_text(json.dumps(history, indent=2), encoding="utf-8")
    elif out.suffix.lower() == ".csv":
        pd.DataFrame(history).to_csv(out, index=False)
    else:
        raise ValueError(f"Unsupported export extension {out.suffix!r}; use '.json' or '.csv'")
    return out


class BertTrainer:
    """High-level BERT training/validation orchestrator with best-metric tracking.

    Supports optional best-model checkpoint saving based on ``selection_metric``
    (default: ``val_f1``) whenever ``save_checkpoint=True`` and ``tokenizer``
    + ``checkpoint_dir`` are provided.
    """

    def __init__(
        self,
        model: PreTrainedModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config_path: Path | str = DEFAULT_CONFIG_PATH,
        device: torch.device | str | None = None,
        learning_rate: float | None = None,
        weight_decay: float | None = None,
        num_epochs: int | None = None,
        max_grad_norm: float | None = None,
        warmup_ratio: float | None = None,
        gradient_accumulation_steps: int | None = None,
        selection_metric: str | None = None,
        tokenizer: PreTrainedTokenizerBase | None = None,
        checkpoint_dir: Path | str | None = None,
        save_checkpoint: bool = False,
    ) -> None:
        cfg = load_bert_experiment_config(config_path)

        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = torch.device(device) if device is not None else get_device()
        self.learning_rate = float(learning_rate if learning_rate is not None else cfg["learning_rate"])
        self.weight_decay = float(weight_decay if weight_decay is not None else cfg.get("weight_decay", 0.01))
        self.num_epochs = int(num_epochs if num_epochs is not None else cfg["num_epochs"])
        self.max_grad_norm = float(max_grad_norm if max_grad_norm is not None else cfg.get("max_grad_norm", 1.0))
        self.warmup_ratio = float(warmup_ratio if warmup_ratio is not None else cfg.get("warmup_ratio", 0.1))
        self.gradient_accumulation_steps = int(
            gradient_accumulation_steps
            if gradient_accumulation_steps is not None
            else cfg.get("gradient_accumulation_steps", 1)
        )
        self.selection_metric = str(
            selection_metric if selection_metric is not None else cfg.get("selection_metric", "val_f1")
        )
        self.tokenizer = tokenizer
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
        self.save_checkpoint = bool(save_checkpoint)

        if self.save_checkpoint and (self.tokenizer is None or self.checkpoint_dir is None):
            raise ValueError(
                "Both tokenizer and checkpoint_dir must be provided when save_checkpoint=True"
            )

        self.model.to(self.device)

        total_steps, warmup_steps = calculate_training_steps(
            num_batches_per_epoch=len(self.train_loader),
            num_epochs=self.num_epochs,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            warmup_ratio=self.warmup_ratio,
        )
        self.optimizer, self.scheduler, self.optimizer_info = create_optimizer_and_scheduler(
            model=self.model,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        self.history: list[dict[str, Any]] = []
        self.best_score: float = float("-inf")
        self.best_epoch: int | None = None
        self.best_checkpoint_meta_path: Path | None = None

    def fit(self) -> list[dict[str, Any]]:
        """Run training and validation for ``self.num_epochs`` epochs."""
        for epoch in range(1, self.num_epochs + 1):
            train_res = train_one_epoch(
                model=self.model,
                dataloader=self.train_loader,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                device=self.device,
                max_grad_norm=self.max_grad_norm,
                gradient_accumulation_steps=self.gradient_accumulation_steps,
            )
            val_res = evaluate_one_epoch(
                model=self.model,
                dataloader=self.val_loader,
                device=self.device,
            )

            record = {
                "epoch": epoch,
                "train_loss": train_res["train_loss"],
                "val_loss": val_res["val_loss"],
                "val_accuracy": val_res["val_accuracy"],
                "val_precision": val_res["val_precision"],
                "val_recall": val_res["val_recall"],
                "val_f1": val_res["val_f1"],
                "val_roc_auc": val_res["val_roc_auc"],
                "learning_rate": train_res["learning_rate"],
                "train_duration_sec": train_res["train_duration_sec"],
                "val_duration_sec": val_res["val_duration_sec"],
            }
            self.history.append(record)

            metric_val = record.get(self.selection_metric)
            if metric_val is not None and float(metric_val) > self.best_score:
                self.best_score = float(metric_val)
                self.best_epoch = epoch
                if self.save_checkpoint and self.tokenizer is not None and self.checkpoint_dir is not None:
                    self.best_checkpoint_meta_path = save_best_checkpoint(
                        model=self.model,
                        tokenizer=self.tokenizer,
                        checkpoint_dir=self.checkpoint_dir,
                        epoch=epoch,
                        metric_name=self.selection_metric,
                        metric_value=self.best_score,
                        extra_metadata={"epoch_metrics": record},
                    )

        return self.history
