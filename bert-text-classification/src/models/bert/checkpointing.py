"""Best-model checkpoint saving and reloading utilities for BERT.

Saves model weights, Hugging Face config, tokenizer files, and structured
metadata (best epoch, selection metric, best validation score) whenever the
tracked validation metric (default: ``val_f1``) improves.

Never accesses test datasets or deletes unrelated files.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from src.utils.reproducibility import get_device

METADATA_FILENAME: str = "checkpoint_metadata.json"


def save_best_checkpoint(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    checkpoint_dir: Path | str,
    epoch: int,
    metric_name: str,
    metric_value: float,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Persist model weights, config, tokenizer, and best-checkpoint metadata.

    Args:
        model: Trained ``PreTrainedModel`` instance.
        tokenizer: Tokenizer used for encoding inputs.
        checkpoint_dir: Destination directory for the saved checkpoint bundle.
        epoch: 1-indexed epoch number achieving the best metric.
        metric_name: Tracked selection metric name (e.g. ``'val_f1'``).
        metric_value: Best metric value achieved at ``epoch``.
        extra_metadata: Optional additional JSON-serializable metadata dict.

    Returns:
        Resolved ``Path`` to the checkpoint metadata JSON file.
    """
    if epoch < 1:
        raise ValueError(f"epoch must be >= 1, got {epoch}")
    if not metric_name or not isinstance(metric_name, str):
        raise ValueError(f"metric_name must be a non-empty string, got {metric_name!r}")

    out_dir = Path(checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save Hugging Face model weights + config.json
    model.save_pretrained(out_dir)

    # Save tokenizer vocabulary & config files alongside model
    tokenizer.save_pretrained(out_dir)

    metadata: dict[str, Any] = {
        "best_epoch": int(epoch),
        "selection_metric": metric_name,
        "best_metric_value": round(float(metric_value), 6),
        "model_class": model.__class__.__name__,
        "model_name": getattr(model.config, "_name_or_path", None),
        "num_labels": int(getattr(model.config, "num_labels", 0)),
        "id2label": dict(getattr(model.config, "id2label", {})),
        "label2id": dict(getattr(model.config, "label2id", {})),
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if extra_metadata:
        metadata["extra"] = extra_metadata

    meta_path = out_dir / METADATA_FILENAME
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return meta_path


def load_best_checkpoint(
    checkpoint_dir: Path | str,
    device: torch.device | str | None = None,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase, dict[str, Any]]:
    """Reload a saved best BERT checkpoint, tokenizer, and metadata.

    Args:
        checkpoint_dir: Directory previously written by ``save_best_checkpoint``.
        device: Optional target device (defaults to ``get_device()``).

    Returns:
        ``(model, tokenizer, metadata)``
    """
    ckpt_path = Path(checkpoint_dir)
    if not ckpt_path.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_path}")

    meta_path = ckpt_path / METADATA_FILENAME
    if not meta_path.is_file():
        raise FileNotFoundError(f"Checkpoint metadata not found: {meta_path}")

    metadata: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    model = AutoModelForSequenceClassification.from_pretrained(ckpt_path)
    tokenizer = AutoTokenizer.from_pretrained(ckpt_path)

    target_device = torch.device(device) if device is not None else get_device()
    model.to(target_device)
    model.eval()
    return model, tokenizer, metadata
