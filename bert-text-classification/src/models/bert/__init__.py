"""BERT configuration, tokenizer analysis, and tokenization pipeline utilities.

Uses lazy attribute loading (PEP 562) to prevent ``runpy`` RuntimeWarning when
running submodules directly via ``python -m src.models.bert.<module>``.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "DEFAULT_BERT_MODEL_NAME": ("bert_config", "DEFAULT_BERT_MODEL_NAME"),
    "EXPECTED_BERT_BASE_SPECS": ("bert_config", "EXPECTED_BERT_BASE_SPECS"),
    "load_bert_experiment_config": ("bert_config", "load_bert_experiment_config"),
    "validate_bert_experiment_config": ("bert_config", "validate_bert_experiment_config"),
    "load_pretrained_bert_config": ("bert_config", "load_pretrained_bert_config"),
    "validate_bert_base_config": ("bert_config", "validate_bert_base_config"),
    "estimate_parameter_count": ("bert_config", "estimate_parameter_count"),
    "get_architecture_summary": ("bert_config", "get_architecture_summary"),
    "load_bert_tokenizer": ("tokenizer_analysis", "load_bert_tokenizer"),
    "inspect_tokenizer_details": ("tokenizer_analysis", "inspect_tokenizer_details"),
    "compute_token_lengths": ("tokenizer_analysis", "compute_token_lengths"),
    "compute_length_distribution_stats": ("tokenizer_analysis", "compute_length_distribution_stats"),
    "compute_truncation_impact": ("tokenizer_analysis", "compute_truncation_impact"),
    "REQUIRED_ENCODING_KEYS": ("tokenization", "REQUIRED_ENCODING_KEYS"),
    "VALID_PADDING_MODES": ("tokenization", "VALID_PADDING_MODES"),
    "load_tokenization_config": ("tokenization", "load_tokenization_config"),
    "validate_tokenized_outputs": ("tokenization", "validate_tokenized_outputs"),
    "tokenize_review": ("tokenization", "tokenize_review"),
    "tokenize_batch": ("tokenization", "tokenize_batch"),
    "validate_labels": ("tokenization", "validate_labels"),
    "IMDbBertDataset": ("dataset", "IMDbBertDataset"),
    "BertDataCollator": ("dataset", "BertDataCollator"),
    "move_batch_to_device": ("dataset", "move_batch_to_device"),
    "create_bert_dataloaders": ("data_loader", "create_bert_dataloaders"),
    "create_eval_dataloader": ("data_loader", "create_eval_dataloader"),
    "DEFAULT_BERT_CHECKPOINT_DIR": ("predictor", "DEFAULT_BERT_CHECKPOINT_DIR"),
    "DEFAULT_SELECTED_THRESHOLD_PATH": ("predictor", "DEFAULT_SELECTED_THRESHOLD_PATH"),
    "DEFAULT_TEMPERATURE_SCALER_PATH": ("predictor", "DEFAULT_TEMPERATURE_SCALER_PATH"),
    "extract_logits_and_predictions": ("predictor", "extract_logits_and_predictions"),
    "load_calibration_settings": ("predictor", "load_calibration_settings"),
    "predict_bert_sentiment": ("predictor", "predict_bert_sentiment"),
    "ID2LABEL": ("model", "ID2LABEL"),
    "LABEL2ID": ("model", "LABEL2ID"),
    "count_parameters": ("model", "count_parameters"),
    "get_model_summary": ("model", "get_model_summary"),
    "load_bert_classifier": ("model", "load_bert_classifier"),
    "run_forward_smoke_test": ("model", "run_forward_smoke_test"),
    "calculate_training_steps": ("trainer", "calculate_training_steps"),
    "create_optimizer_and_scheduler": ("trainer", "create_optimizer_and_scheduler"),
    "train_one_epoch": ("trainer", "train_one_epoch"),
    "evaluate_one_epoch": ("trainer", "evaluate_one_epoch"),
    "export_history": ("trainer", "export_history"),
    "BertTrainer": ("trainer", "BertTrainer"),
    "METADATA_FILENAME": ("checkpointing", "METADATA_FILENAME"),
    "save_best_checkpoint": ("checkpointing", "save_best_checkpoint"),
    "load_best_checkpoint": ("checkpointing", "load_best_checkpoint"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = importlib.import_module(f"{__name__}.{module_name}")
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
