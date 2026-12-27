"""PyTorch Dataset and dynamic-padding collator for IMDb BERT classification.

Does NOT download model weights, run forward passes, or access test datasets.
"""

from __future__ import annotations

from typing import Any, Literal, Sequence

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from src.models.bert.tokenization import validate_labels


class IMDbBertDataset(Dataset):
    """Pre-tokenized PyTorch Dataset returning BERT input tensors and labels.

    Each ``__getitem__`` returns a dictionary of ``torch.long`` tensors:
        - ``input_ids``: shape ``[seq_len]`` (unpadded, ``<= max_length``)
        - ``attention_mask``: shape ``[seq_len]`` (all ``1``s before collation)
        - ``token_type_ids``: shape ``[seq_len]`` (all ``0``s for single reviews)
        - ``labels``: scalar tensor (``0`` = negative, ``1`` = positive)
    """

    def __init__(
        self,
        texts: Sequence[str],
        labels: Sequence[int],
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 256,
        encode_batch_size: int = 1024,
    ) -> None:
        if not isinstance(max_length, int) or isinstance(max_length, bool) or not (1 <= max_length <= 512):
            raise ValueError(f"max_length must be an integer in [1, 512], got {max_length!r}")

        text_list = list(texts)
        label_list = validate_labels(list(labels))

        if len(text_list) == 0:
            raise ValueError("Dataset texts must not be empty")
        if len(text_list) != len(label_list):
            raise ValueError(
                f"texts and labels must have the same length, got {len(text_list)} and {len(label_list)}"
            )
        for i, t in enumerate(text_list):
            if not isinstance(t, str):
                raise TypeError(f"texts[{i}] must be a string, got {type(t).__name__}")

        self.tokenizer = tokenizer
        self.max_length = max_length
        self.labels: list[int] = label_list

        # Encode in batches without padding (dynamic padding happens in collator)
        all_input_ids: list[list[int]] = []
        all_attention_mask: list[list[int]] = []
        all_token_type_ids: list[list[int]] = []

        for start in range(0, len(text_list), encode_batch_size):
            batch_texts = text_list[start : start + encode_batch_size]
            encoded = tokenizer(
                batch_texts,
                add_special_tokens=True,
                truncation=True,
                max_length=max_length,
                padding=False,
                return_attention_mask=True,
                return_token_type_ids=True,
            )
            batch_ids = encoded["input_ids"]
            batch_mask = encoded["attention_mask"]
            batch_types = encoded.get("token_type_ids")
            if batch_types is None:
                batch_types = [[0] * len(seq) for seq in batch_ids]

            all_input_ids.extend(batch_ids)
            all_attention_mask.extend(batch_mask)
            all_token_type_ids.extend(batch_types)

        self._input_ids: list[list[int]] = all_input_ids
        self._attention_mask: list[list[int]] = all_attention_mask
        self._token_type_ids: list[list[int]] = all_token_type_ids
        self.observed_max_length: int = max(len(seq) for seq in self._input_ids)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": torch.tensor(self._input_ids[idx], dtype=torch.long),
            "attention_mask": torch.tensor(self._attention_mask[idx], dtype=torch.long),
            "token_type_ids": torch.tensor(self._token_type_ids[idx], dtype=torch.long),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


class BertDataCollator:
    """Collate variable-length BERT samples into a padded batch of ``torch.long`` tensors.

    By default uses **dynamic padding** (pads to the longest sequence in the
    current batch, capped at ``max_length``). Also supports optional
    ``padding_mode='max_length'``.
    """

    def __init__(
        self,
        pad_token_id: int,
        max_length: int = 256,
        padding_mode: Literal["dynamic", "max_length"] = "dynamic",
    ) -> None:
        if not isinstance(pad_token_id, int) or isinstance(pad_token_id, bool) or pad_token_id < 0:
            raise ValueError(f"pad_token_id must be a non-negative integer, got {pad_token_id!r}")
        if not isinstance(max_length, int) or isinstance(max_length, bool) or not (1 <= max_length <= 512):
            raise ValueError(f"max_length must be an integer in [1, 512], got {max_length!r}")
        if padding_mode not in ("dynamic", "max_length"):
            raise ValueError(
                f"padding_mode must be 'dynamic' or 'max_length', got {padding_mode!r}"
            )
        self.pad_token_id = pad_token_id
        self.max_length = max_length
        self.padding_mode = padding_mode

    def __call__(self, features: Sequence[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        if len(features) == 0:
            raise ValueError("Cannot collate an empty batch")

        longest_in_batch = max(int(f["input_ids"].size(0)) for f in features)
        target_len = self.max_length if self.padding_mode == "max_length" else min(longest_in_batch, self.max_length)
        batch_size = len(features)

        input_ids = torch.full((batch_size, target_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, target_len), dtype=torch.long)
        token_type_ids = torch.zeros((batch_size, target_len), dtype=torch.long)
        labels = torch.zeros(batch_size, dtype=torch.long)

        for i, feat in enumerate(features):
            seq_len = min(int(feat["input_ids"].size(0)), target_len)
            input_ids[i, :seq_len] = feat["input_ids"][:seq_len].to(dtype=torch.long)
            attention_mask[i, :seq_len] = feat["attention_mask"][:seq_len].to(dtype=torch.long)
            if "token_type_ids" in feat:
                token_type_ids[i, :seq_len] = feat["token_type_ids"][:seq_len].to(dtype=torch.long)
            labels[i] = feat["labels"].to(dtype=torch.long)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
            "labels": labels,
        }


def move_batch_to_device(
    batch: dict[str, torch.Tensor],
    device: torch.device | str,
) -> dict[str, torch.Tensor]:
    """Move all tensors in a collated batch to ``device`` (CPU, MPS, or CUDA)."""
    target = torch.device(device)
    return {k: v.to(target) for k, v in batch.items()}
