"""PyTorch DataLoader factory for IMDb BERT training and validation splits.

Uses centralized YAML config, Phase 4 train/validation Parquet splits only,
reproducible shuffling (seed=42), dynamic padding, and Apple Silicon-safe
defaults (``num_workers=0``). Never accesses test datasets or model weights.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import torch
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerBase

from src.config.settings import DEFAULT_CONFIG_PATH, PHASE4_TRAIN_PATH, PHASE4_VAL_PATH
from src.models.bert.bert_config import load_bert_experiment_config
from src.models.bert.dataset import BertDataCollator, IMDbBertDataset
from src.models.bert.tokenizer_analysis import load_bert_tokenizer
from src.preprocessing.dataset_loader import load_cleaned_parquet
from src.utils.reproducibility import get_device


def create_bert_dataloaders(
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    train_path: Path | str = PHASE4_TRAIN_PATH,
    val_path: Path | str = PHASE4_VAL_PATH,
    tokenizer: PreTrainedTokenizerBase | None = None,
    batch_size: int | None = None,
    max_length: int | None = None,
    random_seed: int | None = None,
    num_workers: int = 0,
    padding_mode: Literal["dynamic", "max_length"] = "dynamic",
) -> tuple[DataLoader, DataLoader, dict[str, Any]]:
    """Build reproducible training and validation DataLoaders with dynamic padding.

    Returns:
        ``(train_loader, val_loader, metadata)``
    """
    bert_cfg = load_bert_experiment_config(config_path)
    model_name = str(bert_cfg["model_name"])
    eff_max_len = int(max_length if max_length is not None else bert_cfg["max_length"])
    eff_batch_size = int(batch_size if batch_size is not None else bert_cfg["batch_size"])
    eff_seed = int(random_seed if random_seed is not None else bert_cfg["random_seed"])

    if tokenizer is None:
        tokenizer = load_bert_tokenizer(model_name=model_name)

    X_train, y_train = load_cleaned_parquet(train_path, return_xy=True)
    X_val, y_val = load_cleaned_parquet(val_path, return_xy=True)

    train_dataset = IMDbBertDataset(
        texts=X_train.tolist(),
        labels=y_train.tolist(),
        tokenizer=tokenizer,
        max_length=eff_max_len,
    )
    val_dataset = IMDbBertDataset(
        texts=X_val.tolist(),
        labels=y_val.tolist(),
        tokenizer=tokenizer,
        max_length=eff_max_len,
    )

    pad_token_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else 0
    collator = BertDataCollator(
        pad_token_id=pad_token_id,
        max_length=eff_max_len,
        padding_mode=padding_mode,
    )

    generator = torch.Generator()
    generator.manual_seed(eff_seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=eff_batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=num_workers,
        collate_fn=collator,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=eff_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        collate_fn=collator,
    )

    device = get_device()
    metadata: dict[str, Any] = {
        "model_name": model_name,
        "max_length": eff_max_len,
        "batch_size": eff_batch_size,
        "random_seed": eff_seed,
        "num_workers": num_workers,
        "padding_mode": padding_mode,
        "pad_token_id": pad_token_id,
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
        "train_batches": len(train_loader),
        "val_batches": len(val_loader),
        "train_observed_max_length": train_dataset.observed_max_length,
        "val_observed_max_length": val_dataset.observed_max_length,
        "device": str(device),
    }

    return train_loader, val_loader, metadata


def create_eval_dataloader(
    data_path: Path | str = PHASE4_VAL_PATH,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    tokenizer: PreTrainedTokenizerBase | None = None,
    batch_size: int | None = None,
    max_length: int | None = None,
    num_workers: int = 0,
    padding_mode: Literal["dynamic", "max_length"] = "dynamic",
) -> tuple[DataLoader, dict[str, Any]]:
    """Build a single-split evaluation DataLoader preserving exact row order.

    Never shuffles, never drops the final partial batch, and never loads
    training or test splits unless explicitly passed as ``data_path``.
    """
    bert_cfg = load_bert_experiment_config(config_path)
    model_name = str(bert_cfg["model_name"])
    eff_max_len = int(max_length if max_length is not None else bert_cfg["max_length"])
    eff_batch_size = int(batch_size if batch_size is not None else bert_cfg["batch_size"])

    if tokenizer is None:
        tokenizer = load_bert_tokenizer(model_name=model_name)

    X_eval, y_eval = load_cleaned_parquet(data_path, return_xy=True)

    eval_dataset = IMDbBertDataset(
        texts=X_eval.tolist(),
        labels=y_eval.tolist(),
        tokenizer=tokenizer,
        max_length=eff_max_len,
    )

    pad_token_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else 0
    collator = BertDataCollator(
        pad_token_id=pad_token_id,
        max_length=eff_max_len,
        padding_mode=padding_mode,
    )

    eval_loader = DataLoader(
        eval_dataset,
        batch_size=eff_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        collate_fn=collator,
    )

    device = get_device()
    metadata: dict[str, Any] = {
        "data_path": str(data_path),
        "model_name": model_name,
        "max_length": eff_max_len,
        "batch_size": eff_batch_size,
        "num_workers": num_workers,
        "padding_mode": padding_mode,
        "pad_token_id": pad_token_id,
        "num_samples": len(eval_dataset),
        "num_batches": len(eval_loader),
        "observed_max_length": eval_dataset.observed_max_length,
        "device": str(device),
    }
    return eval_loader, metadata
