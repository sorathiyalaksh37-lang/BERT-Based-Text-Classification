"""Unit tests for BERT logit extraction and evaluation DataLoader (lightweight mocks)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.bert.predictor import extract_logits_and_predictions


class _DummyBertClassifier(torch.nn.Module):
    def __init__(self, logits_to_return: torch.Tensor) -> None:
        super().__init__()
        self._dummy = torch.nn.Parameter(torch.zeros(1))
        self._logits = logits_to_return
        self._cursor = 0

    def forward(self, input_ids: torch.Tensor, **kwargs: torch.Tensor) -> SimpleNamespace:
        bs = input_ids.size(0)
        out = self._logits[self._cursor : self._cursor + bs].to(input_ids.device)
        self._cursor += bs
        return SimpleNamespace(logits=out)


def _collate_tensor_batches(batch: list[tuple[torch.Tensor, ...]]) -> dict[str, torch.Tensor]:
    input_ids, mask, types, labels = zip(*batch)
    return {
        "input_ids": torch.stack(input_ids),
        "attention_mask": torch.stack(mask),
        "token_type_ids": torch.stack(types),
        "labels": torch.stack(labels),
    }


def test_extract_logits_and_predictions_preserves_order_and_shapes() -> None:
    expected_logits = torch.tensor(
        [
            [2.0, -1.0],
            [-1.5, 2.5],
            [0.2, 0.8],
            [3.0, -3.0],
            [-0.5, 1.5],
        ],
        dtype=torch.float32,
    )
    labels = torch.tensor([0, 1, 1, 0, 0], dtype=torch.long)
    ds = TensorDataset(
        torch.ones((5, 4), dtype=torch.long),
        torch.ones((5, 4), dtype=torch.long),
        torch.zeros((5, 4), dtype=torch.long),
        labels,
    )
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=_collate_tensor_batches)
    model = _DummyBertClassifier(expected_logits)

    res = extract_logits_and_predictions(model, loader, device="cpu")
    assert res["logits"].shape == (5, 2)
    assert res["probabilities"].shape == (5, 2)
    assert np.allclose(res["logits"], expected_logits.numpy(), atol=1e-6)
    assert np.allclose(res["probabilities"].sum(axis=1), 1.0, atol=1e-6)
    assert res["predictions"].tolist() == [0, 1, 1, 0, 1]
    assert res["labels"].tolist() == [0, 1, 1, 0, 0]
    assert res["is_correct"].tolist() == [1, 1, 1, 1, 0]


def test_extract_logits_rejects_non_finite_logits() -> None:
    bad_logits = torch.tensor([[float("nan"), 0.0], [1.0, 2.0]])
    ds = TensorDataset(
        torch.ones((2, 4), dtype=torch.long),
        torch.ones((2, 4), dtype=torch.long),
        torch.zeros((2, 4), dtype=torch.long),
        torch.tensor([0, 1], dtype=torch.long),
    )
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=_collate_tensor_batches)
    model = _DummyBertClassifier(bad_logits)

    with pytest.raises(ValueError, match="Non-finite logits"):
        extract_logits_and_predictions(model, loader, device="cpu")
