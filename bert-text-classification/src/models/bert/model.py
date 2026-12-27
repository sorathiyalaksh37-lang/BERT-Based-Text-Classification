"""Pretrained BERT sequence-classification model initialization and inspection.

Uses ``AutoModelForSequenceClassification`` (never ``AutoModelForMaskedLM``).
All parameters remain trainable for subsequent fine-tuning. Does NOT train,
compute loss, run optimizer updates, or access test datasets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, PreTrainedModel

from src.config.settings import DEFAULT_CONFIG_PATH
from src.models.bert.bert_config import load_bert_experiment_config
from src.models.bert.dataset import move_batch_to_device
from src.utils.reproducibility import get_device, set_seed

ID2LABEL: dict[int, str] = {0: "NEGATIVE", 1: "POSITIVE"}
LABEL2ID: dict[str, int] = {"NEGATIVE": 0, "POSITIVE": 1}


def count_parameters(model: torch.nn.Module) -> dict[str, int]:
    """Count total, trainable, non-trainable, encoder, and head parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable = total - trainable

    encoder = 0
    if hasattr(model, "bert"):
        encoder = sum(p.numel() for p in model.bert.parameters())

    classifier_head = 0
    if hasattr(model, "classifier"):
        classifier_head = sum(p.numel() for p in model.classifier.parameters())

    return {
        "total": int(total),
        "trainable": int(trainable),
        "non_trainable": int(non_trainable),
        "encoder": int(encoder),
        "classifier_head": int(classifier_head),
    }


def get_model_summary(model: PreTrainedModel) -> dict[str, Any]:
    """Return structured architecture, device, dtype, and parameter summary."""
    first_param = next(model.parameters())
    cfg = model.config
    return {
        "model_class": model.__class__.__name__,
        "model_type": getattr(cfg, "model_type", None),
        "model_name": getattr(cfg, "_name_or_path", None),
        "num_hidden_layers": int(getattr(cfg, "num_hidden_layers", 0)),
        "num_attention_heads": int(getattr(cfg, "num_attention_heads", 0)),
        "hidden_size": int(getattr(cfg, "hidden_size", 0)),
        "intermediate_size": int(getattr(cfg, "intermediate_size", 0)),
        "vocab_size": int(getattr(cfg, "vocab_size", 0)),
        "max_position_embeddings": int(getattr(cfg, "max_position_embeddings", 0)),
        "num_labels": int(getattr(cfg, "num_labels", 0)),
        "id2label": dict(getattr(cfg, "id2label", {})),
        "label2id": dict(getattr(cfg, "label2id", {})),
        "device": str(first_param.device),
        "dtype": str(first_param.dtype),
        "is_training_mode": bool(model.training),
        "parameters": count_parameters(model),
    }


def load_bert_classifier(
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    model_name: str | None = None,
    num_labels: int | None = None,
    random_seed: int | None = None,
    device: torch.device | str | None = None,
    local_files_only: bool = False,
) -> tuple[PreTrainedModel, torch.device]:
    """Load pretrained ``AutoModelForSequenceClassification`` with binary head.

    Sets the random seed before instantiating the model so that the newly
    initialized classification head weights are reproducible. All parameters
    remain trainable. Moves the model to ``device`` (defaults to ``get_device()``).
    """
    bert_cfg = load_bert_experiment_config(config_path)
    eff_model_name = str(model_name if model_name is not None else bert_cfg["model_name"])
    eff_num_labels = int(num_labels if num_labels is not None else bert_cfg["num_labels"])
    eff_seed = int(random_seed if random_seed is not None else bert_cfg["random_seed"])

    if not eff_model_name.strip():
        raise ValueError(f"model_name must be a non-empty string, got {eff_model_name!r}")
    if eff_num_labels != 2:
        raise ValueError(
            f"Binary sentiment classification requires num_labels=2, got {eff_num_labels!r}"
        )

    set_seed(eff_seed)

    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            eff_model_name,
            num_labels=eff_num_labels,
            id2label=dict(ID2LABEL),
            label2id=dict(LABEL2ID),
            local_files_only=local_files_only,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load AutoModelForSequenceClassification for {eff_model_name!r}: {exc}"
        ) from exc

    # Ensure all parameters are trainable for subsequent fine-tuning
    for param in model.parameters():
        param.requires_grad = True

    target_device = torch.device(device) if device is not None else get_device()
    model.to(target_device)

    if int(model.config.num_labels) != 2:
        raise ValueError(f"Expected model.config.num_labels == 2, got {model.config.num_labels}")

    return model, target_device


def run_forward_smoke_test(
    model: PreTrainedModel,
    batch: dict[str, torch.Tensor],
    device: torch.device | str,
    n_samples: int = 2,
    restore_train_mode: bool = True,
) -> dict[str, Any]:
    """Run a no-grad forward-pass smoke test on ``n_samples`` from a batch.

    Does NOT compute loss or update any model parameters.
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
    available = int(batch["input_ids"].size(0))
    if available < n_samples:
        raise ValueError(f"Batch has only {available} sample(s); need {n_samples}")

    mini_batch = {
        k: v[:n_samples]
        for k, v in batch.items()
        if k in ("input_ids", "attention_mask", "token_type_ids")
    }
    mini_batch = move_batch_to_device(mini_batch, device)

    was_training = bool(model.training)
    model.eval()
    with torch.inference_mode():
        outputs = model(**mini_batch)
        logits = outputs.logits

    if logits.shape != (n_samples, int(model.config.num_labels)):
        raise ValueError(
            f"Unexpected logits shape {tuple(logits.shape)}; "
            f"expected {(n_samples, int(model.config.num_labels))}"
        )
    if not torch.isfinite(logits).all():
        raise ValueError("Forward-pass smoke test produced non-finite logits!")

    result = {
        "input_shape": tuple(mini_batch["input_ids"].shape),
        "logits_shape": tuple(logits.shape),
        "logits_device": str(logits.device),
        "logits_dtype": str(logits.dtype),
        "all_finite": True,
        "logits_sample": logits.detach().cpu().tolist(),
        "eval_mode_during_test": True,
    }

    if restore_train_mode:
        model.train()
    elif not was_training:
        model.eval()
    result["final_training_mode"] = bool(model.training)
    return result
