"""BERT inference and raw-logit extraction utilities for fine-tuned checkpoints.

Reuses ``load_best_checkpoint``, ``clean_text``, ``tokenize_batch``, and
``move_batch_to_device``. Does not retrain models or access test datasets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence, Union

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from src.config.settings import DEFAULT_MAX_SEQ_LENGTH, MODELS_DIR, POSITIVE_LABEL
from src.models.bert.checkpointing import load_best_checkpoint
from src.models.bert.dataset import move_batch_to_device
from src.models.bert.tokenization import tokenize_batch
from src.preprocessing.text_cleaner import clean_text
from src.utils.reproducibility import get_device

DEFAULT_BERT_CHECKPOINT_DIR: Path = MODELS_DIR / "bert" / "best_checkpoint"
LABEL_TO_TEXT: dict[int, str] = {0: "NEGATIVE", 1: "POSITIVE"}


def extract_logits_and_predictions(
    model: PreTrainedModel,
    dataloader: DataLoader,
    device: torch.device | str | None = None,
    pos_label: int = POSITIVE_LABEL,
) -> dict[str, np.ndarray]:
    """Run evaluation-mode inference over a DataLoader and return raw logits & probs.

    Preserves the exact iteration order of ``dataloader``.
    """
    if len(dataloader) == 0:
        raise ValueError("Evaluation dataloader must not be empty")

    target_device = torch.device(device) if device is not None else get_device()
    model.to(target_device)
    model.eval()

    all_logits: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    with torch.inference_mode():
        for raw_batch in dataloader:
            model_inputs = {
                k: v
                for k, v in raw_batch.items()
                if k in ("input_ids", "attention_mask", "token_type_ids")
            }
            batch = move_batch_to_device(model_inputs, target_device)
            logits = model(**batch).logits

            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite logits encountered during BERT inference")

            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)

            all_logits.append(logits.detach().cpu().numpy().astype(np.float64))
            all_probs.append(probs.detach().cpu().numpy().astype(np.float64))
            all_preds.append(preds.detach().cpu().numpy().astype(np.int64))

            if "labels" in raw_batch:
                all_labels.append(raw_batch["labels"].detach().cpu().numpy().astype(np.int64))

    logits_arr = np.concatenate(all_logits, axis=0)
    probs_arr = np.concatenate(all_probs, axis=0)
    preds_arr = np.concatenate(all_preds, axis=0)
    confidence_arr = np.max(probs_arr, axis=1)

    result: dict[str, np.ndarray] = {
        "logits": logits_arr,
        "probabilities": probs_arr,
        "negative_probability": probs_arr[:, 0],
        "positive_probability": probs_arr[:, pos_label],
        "predictions": preds_arr,
        "confidence": confidence_arr,
    }
    if all_labels:
        labels_arr = np.concatenate(all_labels, axis=0)
        result["labels"] = labels_arr
        result["is_correct"] = (preds_arr == labels_arr).astype(np.int64)

    return result


def predict_bert_sentiment(
    texts: Union[str, Sequence[str]],
    checkpoint_dir: Path | str = DEFAULT_BERT_CHECKPOINT_DIR,
    device: torch.device | str | None = None,
    apply_cleaning: bool = True,
    max_length: int = DEFAULT_MAX_SEQ_LENGTH,
    batch_size: int = 16,
    temperature: float = 1.0,
    threshold: float | None = None,
) -> list[dict[str, Any]]:
    """Predict sentiment for raw or cleaned review strings using a saved BERT checkpoint.

    Args:
        texts: Single review string or sequence of non-empty review strings.
        checkpoint_dir: Directory containing the saved BERT checkpoint and tokenizer.
        device: Optional target device (defaults to ``get_device()``).
        apply_cleaning: Whether to apply ``clean_text()`` before tokenization.
        max_length: Maximum WordPiece sequence length.
        batch_size: Inference batch size.
        temperature: Positive temperature divisor applied to logits before softmax.
        threshold: Optional positive-class probability threshold (defaults to argmax).
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if threshold is not None and not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must be in [0.0, 1.0], got {threshold}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    if isinstance(texts, str):
        text_list = [texts]
    elif isinstance(texts, Sequence) and not isinstance(texts, (bytes, bytearray)):
        text_list = list(texts)
    else:
        raise TypeError(f"texts must be a string or sequence of strings, got {type(texts).__name__}")

    if len(text_list) == 0:
        raise ValueError("texts must not be empty")
    for i, item in enumerate(text_list):
        if not isinstance(item, str) or item.strip() == "":
            raise ValueError(f"texts[{i}] must be a non-empty string")

    processed = [clean_text(t) if apply_cleaning else t for t in text_list]

    target_device = torch.device(device) if device is not None else get_device()
    model, tokenizer, _ = load_best_checkpoint(checkpoint_dir, device=target_device)
    model.eval()

    results: list[dict[str, Any]] = []
    with torch.inference_mode():
        for start in range(0, len(processed), batch_size):
            chunk = processed[start : start + batch_size]
            encoded = tokenize_batch(
                chunk,
                tokenizer=tokenizer,
                max_length=max_length,
                padding="dynamic",
                validate=False,
            )
            inputs = {
                k: torch.tensor(v, dtype=torch.long, device=target_device)
                for k, v in encoded.items()
            }
            logits = model(**inputs).logits
            scaled_logits = logits / float(temperature)
            probs = torch.softmax(scaled_logits, dim=-1)

            logits_np = logits.detach().cpu().numpy()
            probs_np = probs.detach().cpu().numpy()

            for logit_row, prob_row in zip(logits_np, probs_np):
                pos_prob = float(prob_row[1])
                neg_prob = float(prob_row[0])
                if threshold is not None:
                    pred = int(pos_prob >= threshold)
                else:
                    pred = int(np.argmax(prob_row))
                results.append(
                    {
                        "label": pred,
                        "sentiment": LABEL_TO_TEXT[pred],
                        "negative_probability": neg_prob,
                        "positive_probability": pos_prob,
                        "confidence": float(max(neg_prob, pos_prob)),
                        "logits": [float(logit_row[0]), float(logit_row[1])],
                    }
                )

    return results
