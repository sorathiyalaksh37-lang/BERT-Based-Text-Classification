"""Reusable BERT WordPiece tokenization pipeline (no model weights loaded).

Supports single-review and batch tokenization using the centralized YAML
configuration (``bert-base-uncased``, ``max_length=256``), automatic special
token handling (``[CLS]``, ``[SEP]``, ``[PAD]``), truncation, dynamic vs.
fixed-length padding, and strict output validation.

Never loads ``AutoModel`` or ``AutoModelForSequenceClassification``, never
creates DataLoaders, and never accesses test datasets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Sequence

from transformers import PreTrainedTokenizerBase

from src.config.settings import DEFAULT_CONFIG_PATH, NEGATIVE_LABEL, POSITIVE_LABEL
from src.models.bert.bert_config import load_bert_experiment_config
from src.models.bert.tokenizer_analysis import load_bert_tokenizer

REQUIRED_ENCODING_KEYS: tuple[str, ...] = ("input_ids", "attention_mask", "token_type_ids")
VALID_PADDING_MODES: tuple[str, ...] = ("none", "dynamic", "max_length")
VALID_LABELS: set[int] = {NEGATIVE_LABEL, POSITIVE_LABEL}

PaddingMode = Literal["none", "dynamic", "max_length"]


def load_tokenization_config(config_path: Path | str = DEFAULT_CONFIG_PATH) -> tuple[str, int]:
    """Return ``(model_name, max_length)`` from the centralized BERT YAML config."""
    bert_cfg = load_bert_experiment_config(config_path)
    return str(bert_cfg["model_name"]), int(bert_cfg["max_length"])


def _resolve_padding_arg(padding: PaddingMode | bool | str) -> bool | str:
    """Normalize padding mode into a Hugging Face tokenizer ``padding`` argument."""
    if padding is False or padding == "none":
        return False
    if padding is True or padding == "dynamic" or padding == "longest":
        return "longest"
    if padding == "max_length":
        return "max_length"
    raise ValueError(
        f"Invalid padding mode {padding!r}. Expected one of: 'none' (False), "
        f"'dynamic' ('longest'/True), or 'max_length'."
    )


def _ensure_token_type_ids(encoding: dict[str, Any]) -> dict[str, Any]:
    """Guarantee ``token_type_ids`` is present (all zeros for single-segment text)."""
    if "token_type_ids" not in encoding or encoding["token_type_ids"] is None:
        input_ids = encoding["input_ids"]
        if input_ids and isinstance(input_ids[0], list):
            encoding["token_type_ids"] = [[0] * len(seq) for seq in input_ids]
        else:
            encoding["token_type_ids"] = [0] * len(input_ids)
    return encoding


def validate_tokenized_outputs(
    encoding: dict[str, list[int]] | dict[str, list[list[int]]],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    expect_fixed_length: bool = False,
) -> None:
    """Validate single or batched tokenized outputs strictly.

    Checks:
        - Required keys (``input_ids``, ``attention_mask``, ``token_type_ids``).
        - Matching lengths across all three fields for every sequence.
        - Sequence length ``<= max_length`` (and ``== max_length`` if fixed padding).
        - All token IDs are integers within ``[0, vocab_size - 1]``.
        - ``attention_mask`` contains strictly ``0`` and ``1``.
        - Padded positions (``pad_token_id``) have ``attention_mask == 0``,
          and non-padded positions have ``attention_mask == 1``.
        - ``[CLS]`` starts every non-empty sequence; ``[SEP]`` ends the active content.
    """
    missing = [k for k in REQUIRED_ENCODING_KEYS if k not in encoding]
    if missing:
        raise ValueError(f"Missing required encoding key(s): {missing}")

    raw_ids = encoding["input_ids"]
    raw_mask = encoding["attention_mask"]
    raw_types = encoding["token_type_ids"]

    is_batch = isinstance(raw_ids, list) and (len(raw_ids) == 0 or isinstance(raw_ids[0], list))
    if is_batch:
        ids_batch: list[list[int]] = raw_ids  # type: ignore[assignment]
        mask_batch: list[list[int]] = raw_mask  # type: ignore[assignment]
        types_batch: list[list[int]] = raw_types  # type: ignore[assignment]
    else:
        ids_batch = [raw_ids]  # type: ignore[list-item]
        mask_batch = [raw_mask]  # type: ignore[list-item]
        types_batch = [raw_types]  # type: ignore[list-item]

    if not (len(ids_batch) == len(mask_batch) == len(types_batch)):
        raise ValueError("Batch lengths mismatch across input_ids, attention_mask, and token_type_ids")

    vocab_size = int(tokenizer.vocab_size)
    pad_id = tokenizer.pad_token_id
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id

    for idx, (ids, mask, types) in enumerate(zip(ids_batch, mask_batch, types_batch)):
        if not (len(ids) == len(mask) == len(types)):
            raise ValueError(
                f"Sequence {idx}: length mismatch (input_ids={len(ids)}, "
                f"attention_mask={len(mask)}, token_type_ids={len(types)})"
            )
        if len(ids) > max_length:
            raise ValueError(
                f"Sequence {idx}: length {len(ids)} exceeds max_length={max_length}"
            )
        if expect_fixed_length and len(ids) != max_length:
            raise ValueError(
                f"Sequence {idx}: expected fixed length {max_length}, got {len(ids)}"
            )

        for pos, tid in enumerate(ids):
            if not isinstance(tid, int) or isinstance(tid, bool) or not (0 <= tid < vocab_size):
                raise ValueError(
                    f"Sequence {idx}, pos {pos}: invalid token ID {tid!r} (vocab_size={vocab_size})"
                )

        for pos, mval in enumerate(mask):
            if not isinstance(mval, int) or isinstance(mval, bool) or mval not in (0, 1):
                raise ValueError(f"Sequence {idx}, pos {pos}: attention_mask must be 0 or 1, got {mval!r}")

        if pad_id is not None:
            for pos, (tid, mval) in enumerate(zip(ids, mask)):
                if tid == pad_id and mval != 0:
                    raise ValueError(
                        f"Sequence {idx}, pos {pos}: PAD token ({pad_id}) must have attention_mask=0, got {mval}"
                    )
                if tid != pad_id and mval != 1:
                    raise ValueError(
                        f"Sequence {idx}, pos {pos}: non-PAD token ({tid}) must have attention_mask=1, got {mval}"
                    )

        # Verify [CLS] and [SEP] on active (non-padded) span
        active_len = sum(mask)
        if active_len >= 2:
            if cls_id is not None and ids[0] != cls_id:
                raise ValueError(
                    f"Sequence {idx}: expected [CLS] ({cls_id}) at position 0, got {ids[0]}"
                )
            if sep_id is not None and ids[active_len - 1] != sep_id:
                raise ValueError(
                    f"Sequence {idx}: expected [SEP] ({sep_id}) at active end pos {active_len - 1}, "
                    f"got {ids[active_len - 1]}"
                )


def tokenize_review(
    text: str,
    tokenizer: PreTrainedTokenizerBase | None = None,
    max_length: int | None = None,
    padding: PaddingMode | bool | str = "none",
    validate: bool = True,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
) -> dict[str, list[int]]:
    """Tokenize a single review string into BERT numerical inputs.

    Does not modify ``text``. Defaults to no padding (``padding='none'``) so
    dynamic batch padding can be applied later when creating DataLoaders.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")

    if tokenizer is None or max_length is None:
        cfg_model, cfg_max_len = load_tokenization_config(config_path)
        if tokenizer is None:
            tokenizer = load_bert_tokenizer(model_name=cfg_model)
        if max_length is None:
            max_length = cfg_max_len

    if not isinstance(max_length, int) or isinstance(max_length, bool) or not (1 <= max_length <= 512):
        raise ValueError(f"max_length must be an integer in [1, 512], got {max_length!r}")

    hf_padding = _resolve_padding_arg(padding)
    encoded = dict(
        tokenizer(
            text,
            add_special_tokens=True,
            truncation=True,
            max_length=max_length,
            padding=hf_padding,
            return_attention_mask=True,
            return_token_type_ids=True,
        )
    )
    encoded = _ensure_token_type_ids(encoded)

    result: dict[str, list[int]] = {
        "input_ids": list(encoded["input_ids"]),
        "attention_mask": list(encoded["attention_mask"]),
        "token_type_ids": list(encoded["token_type_ids"]),
    }

    if validate:
        validate_tokenized_outputs(
            result,
            tokenizer=tokenizer,
            max_length=max_length,
            expect_fixed_length=(hf_padding == "max_length"),
        )

    return result


def tokenize_batch(
    texts: Sequence[str],
    tokenizer: PreTrainedTokenizerBase | None = None,
    max_length: int | None = None,
    padding: PaddingMode | bool | str = "dynamic",
    validate: bool = True,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
) -> dict[str, list[list[int]]]:
    """Tokenize a sequence of review strings into batched BERT numerical inputs.

    Padding modes:
        - ``'none'`` / ``False``: variable-length sequences (no padding added).
        - ``'dynamic'`` / ``'longest'`` / ``True``: pad to the longest sequence
          in this batch (capped at ``max_length``).
        - ``'max_length'``: pad every sequence to exactly ``max_length``.
    """
    if not isinstance(texts, Sequence) or isinstance(texts, (str, bytes, bytearray)):
        raise TypeError(f"texts must be a sequence of strings, got {type(texts).__name__}")
    text_list = list(texts)
    if len(text_list) == 0:
        raise ValueError("texts must not be empty")
    for i, item in enumerate(text_list):
        if not isinstance(item, str):
            raise TypeError(f"texts[{i}] must be a string, got {type(item).__name__}")

    if tokenizer is None or max_length is None:
        cfg_model, cfg_max_len = load_tokenization_config(config_path)
        if tokenizer is None:
            tokenizer = load_bert_tokenizer(model_name=cfg_model)
        if max_length is None:
            max_length = cfg_max_len

    if not isinstance(max_length, int) or isinstance(max_length, bool) or not (1 <= max_length <= 512):
        raise ValueError(f"max_length must be an integer in [1, 512], got {max_length!r}")

    hf_padding = _resolve_padding_arg(padding)
    encoded = dict(
        tokenizer(
            text_list,
            add_special_tokens=True,
            truncation=True,
            max_length=max_length,
            padding=hf_padding,
            return_attention_mask=True,
            return_token_type_ids=True,
        )
    )
    encoded = _ensure_token_type_ids(encoded)

    result: dict[str, list[list[int]]] = {
        "input_ids": [list(seq) for seq in encoded["input_ids"]],
        "attention_mask": [list(seq) for seq in encoded["attention_mask"]],
        "token_type_ids": [list(seq) for seq in encoded["token_type_ids"]],
    }

    if validate:
        validate_tokenized_outputs(
            result,
            tokenizer=tokenizer,
            max_length=max_length,
            expect_fixed_length=(hf_padding == "max_length"),
        )

    return result


def validate_labels(labels: Sequence[int]) -> list[int]:
    """Validate binary sentiment labels strictly match ``{0, 1}`` without remapping."""
    if not isinstance(labels, Sequence) or isinstance(labels, (str, bytes, bytearray)):
        raise TypeError(f"labels must be a sequence of integers, got {type(labels).__name__}")
    out: list[int] = []
    for i, val in enumerate(labels):
        if not isinstance(val, int) or isinstance(val, bool) or val not in VALID_LABELS:
            raise ValueError(
                f"labels[{i}]={val!r} is invalid; expected 0 (negative) or 1 (positive)."
            )
        out.append(val)
    return out
