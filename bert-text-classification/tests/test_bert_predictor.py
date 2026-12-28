"""Unit tests for BERT logit extraction and calibrated/uncalibrated prediction."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import src.models.bert.predictor as predictor_mod
from src.models.bert.predictor import (
    extract_logits_and_predictions,
    load_calibration_settings,
    predict_bert_sentiment,
)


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


class _MockTokenizer:
    def __call__(self, texts, **kwargs):
        n = len(texts)
        return {
            "input_ids": [[101, 2023, 102] for _ in range(n)],
            "attention_mask": [[1, 1, 1] for _ in range(n)],
            "token_type_ids": [[0, 0, 0] for _ in range(n)],
        }


def _write_calibration_fixtures(
    tmp_path: Path, temperature: float = 2.0, threshold: float = 0.43
) -> tuple[Path, Path]:
    scaler_path = tmp_path / "temperature_scaler.json"
    threshold_path = tmp_path / "selected_threshold.json"
    scaler_path.write_text(json.dumps({"temperature": temperature, "is_fitted": True}), encoding="utf-8")
    threshold_path.write_text(json.dumps({"selected_threshold": threshold}), encoding="utf-8")
    return scaler_path, threshold_path


def test_load_calibration_settings_valid_and_errors(tmp_path: Path) -> None:
    scaler_path, threshold_path = _write_calibration_fixtures(tmp_path, temperature=2.193095, threshold=0.43)
    temp, thr = load_calibration_settings(scaler_path=scaler_path, threshold_path=threshold_path)
    assert temp == pytest.approx(2.193095)
    assert thr == pytest.approx(0.43)

    # Missing files
    with pytest.raises(FileNotFoundError):
        load_calibration_settings(scaler_path=tmp_path / "missing.json", threshold_path=threshold_path)
    with pytest.raises(FileNotFoundError):
        load_calibration_settings(scaler_path=scaler_path, threshold_path=tmp_path / "missing_thr.json")

    # Invalid temperature
    bad_scaler = tmp_path / "bad_scaler.json"
    bad_scaler.write_text(json.dumps({"temperature": -0.5}), encoding="utf-8")
    with pytest.raises(ValueError, match="temperature"):
        load_calibration_settings(scaler_path=bad_scaler, threshold_path=threshold_path)

    # Invalid threshold (> 1.0 and missing key)
    bad_thr = tmp_path / "bad_thr.json"
    bad_thr.write_text(json.dumps({"selected_threshold": 1.2}), encoding="utf-8")
    with pytest.raises(ValueError, match="selected_threshold"):
        load_calibration_settings(scaler_path=scaler_path, threshold_path=bad_thr)

    missing_key_thr = tmp_path / "missing_key_thr.json"
    missing_key_thr.write_text(json.dumps({"other": 0.43}), encoding="utf-8")
    with pytest.raises(ValueError, match="selected_threshold"):
        load_calibration_settings(scaler_path=scaler_path, threshold_path=missing_key_thr)


def test_predict_bert_sentiment_baseline_vs_calibrated_and_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Logits [0.2, -0.2]:
    #   Uncalibrated (T=1.0): pos_prob = sigmoid(-0.4) ~= 0.4013 -> NEGATIVE (conf ~= 0.5987)
    #   Calibrated (T=2.0, thr=0.43): pos_prob = sigmoid(-0.2) ~= 0.4502 in [0.43, 0.50) -> POSITIVE (conf ~= 0.4502)
    fixed_logits = torch.tensor([[0.2, -0.2]], dtype=torch.float32)

    def _fake_load_checkpoint(checkpoint_dir, device=None):
        return _DummyBertClassifier(fixed_logits), _MockTokenizer(), {"best_epoch": 3}

    monkeypatch.setattr(predictor_mod, "load_best_checkpoint", _fake_load_checkpoint)
    scaler_path, threshold_path = _write_calibration_fixtures(tmp_path, temperature=2.0, threshold=0.43)

    # 1. Backward-compatible baseline (use_calibration=False)
    base_res = predict_bert_sentiment("A decent film.", device="cpu")
    assert len(base_res) == 1
    b = base_res[0]
    expected_base_pos = 1.0 / (1.0 + math.exp(0.4))
    assert b["label"] == 0
    assert b["sentiment"] == "NEGATIVE"
    assert b["positive_probability"] == pytest.approx(expected_base_pos, abs=1e-6)
    assert b["negative_probability"] == pytest.approx(1.0 - expected_base_pos, abs=1e-6)
    assert b["confidence"] == pytest.approx(b["negative_probability"], abs=1e-6)
    assert b["is_calibrated"] is False
    assert b["temperature"] == pytest.approx(1.0)
    assert b["applied_threshold"] == pytest.approx(0.50)

    # 2. Calibrated inference (T=2.0 applied once before softmax, threshold=0.43 -> POSITIVE with conf=0.4502)
    cal_res = predict_bert_sentiment(
        "A decent film.",
        device="cpu",
        use_calibration=True,
        scaler_path=scaler_path,
        threshold_path=threshold_path,
    )
    c = cal_res[0]
    expected_cal_pos = 1.0 / (1.0 + math.exp(0.2))  # ~0.450166 in [0.43, 0.50)
    assert 0.43 <= c["positive_probability"] < 0.50
    assert c["label"] == 1
    assert c["sentiment"] == "POSITIVE"
    assert c["positive_probability"] == pytest.approx(expected_cal_pos, abs=1e-6)
    # Confidence must be the predicted class (POSITIVE) probability, not max(neg, pos)
    assert c["confidence"] == pytest.approx(c["positive_probability"], abs=1e-6)
    assert c["is_calibrated"] is True
    assert c["temperature"] == pytest.approx(2.0)
    assert c["applied_threshold"] == pytest.approx(0.43)
    assert c["logits"] == pytest.approx([0.2, -0.2], abs=1e-6)

    # 3. Explicit temperature & threshold overrides when use_calibration=True
    ovr_res = predict_bert_sentiment(
        "A decent film.",
        device="cpu",
        use_calibration=True,
        temperature=1.0,
        threshold=0.50,
        scaler_path=scaler_path,
        threshold_path=threshold_path,
    )
    o = ovr_res[0]
    assert o["label"] == 0
    assert o["sentiment"] == "NEGATIVE"
    assert o["temperature"] == pytest.approx(1.0)
    assert o["applied_threshold"] == pytest.approx(0.50)
    assert o["is_calibrated"] is True


@pytest.mark.parametrize(
    "bad_texts,exc_type,msg_part",
    [
        ("", ValueError, "non-empty string"),
        (" ", ValueError, "non-empty string"),
        ([], ValueError, "must not be empty"),
        (None, TypeError, "string or sequence of strings"),
        (123, TypeError, "string or sequence of strings"),
        (b"raw bytes", TypeError, "string or sequence of strings"),
        (["valid review", 123], ValueError, "non-empty string"),
    ],
)
def test_predict_bert_sentiment_input_validation(
    bad_texts, exc_type: type[Exception], msg_part: str
) -> None:
    with pytest.raises(exc_type, match=msg_part):
        predict_bert_sentiment(bad_texts, device="cpu")


@pytest.mark.parametrize(
    "kwargs,msg_part",
    [
        ({"temperature": 0.0}, "temperature"),
        ({"temperature": -1.0}, "temperature"),
        ({"temperature": float("nan")}, "temperature"),
        ({"temperature": float("inf")}, "temperature"),
        ({"threshold": -0.01}, "threshold"),
        ({"threshold": 1.01}, "threshold"),
        ({"threshold": float("nan")}, "threshold"),
        ({"batch_size": 0}, "batch_size"),
        ({"batch_size": -3}, "batch_size"),
    ],
)
def test_predict_bert_sentiment_parameter_validation(kwargs: dict, msg_part: str) -> None:
    with pytest.raises(ValueError, match=msg_part):
        predict_bert_sentiment("A valid review.", device="cpu", **kwargs)


def test_predict_bert_sentiment_multi_review_batching(monkeypatch: pytest.MonkeyPatch) -> None:
    logits_per_review = torch.tensor(
        [
            [2.0, -2.0],   # NEGATIVE
            [-2.0, 2.0],   # POSITIVE
            [1.0, -1.0],   # NEGATIVE
            [-1.5, 1.5],   # POSITIVE
            [0.5, -0.5],   # NEGATIVE
        ],
        dtype=torch.float32,
    )
    model = _DummyBertClassifier(logits_per_review)

    def _fake_load(checkpoint_dir, device=None):
        return model, _MockTokenizer(), {"best_epoch": 3}

    monkeypatch.setattr(predictor_mod, "load_best_checkpoint", _fake_load)

    reviews = [f"Review number {i}" for i in range(5)]
    results = predict_bert_sentiment(reviews, device="cpu", batch_size=2, use_calibration=False)

    assert len(results) == 5
    expected_keys = {
        "label",
        "sentiment",
        "negative_probability",
        "positive_probability",
        "confidence",
        "logits",
        "is_calibrated",
        "temperature",
        "applied_threshold",
    }
    expected_labels = [0, 1, 0, 1, 0]
    for idx, (out, exp_label) in enumerate(zip(results, expected_labels)):
        assert expected_keys.issubset(out.keys())
        assert out["label"] == exp_label
        assert out["logits"] == pytest.approx(logits_per_review[idx].tolist(), abs=1e-6)
        neg_p, pos_p = out["negative_probability"], out["positive_probability"]
        assert 0.0 <= neg_p <= 1.0 and 0.0 <= pos_p <= 1.0
        assert neg_p + pos_p == pytest.approx(1.0, abs=1e-6)
        assert out["confidence"] == pytest.approx(pos_p if exp_label == 1 else neg_p, abs=1e-9)


def test_predict_bert_sentiment_long_review_and_cleaning(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_texts: list[str] = []
    captured_lengths: list[int] = []

    class _CapturingTokenizer:
        def __call__(self, texts, max_length=256, truncation=True, **kwargs):
            captured_texts.extend(texts)
            ids_batch = []
            for t in texts:
                words = t.split()
                seq_len = min(len(words) + 2, max_length) if truncation else len(words) + 2
                captured_lengths.append(seq_len)
                ids_batch.append([101] + [2023] * (seq_len - 2) + [102])
            max_seq = max(len(s) for s in ids_batch)
            return {
                "input_ids": [s + [0] * (max_seq - len(s)) for s in ids_batch],
                "attention_mask": [[1] * len(s) + [0] * (max_seq - len(s)) for s in ids_batch],
                "token_type_ids": [[0] * max_seq for _ in ids_batch],
            }

    def _fake_load(checkpoint_dir, device=None):
        return _DummyBertClassifier(torch.tensor([[-1.0, 2.0]], dtype=torch.float32)), _CapturingTokenizer(), {}

    monkeypatch.setattr(predictor_mod, "load_best_checkpoint", _fake_load)

    long_html_review = "<br /><br />" + " ".join(["movie"] * 500) + " &amp; great!"
    res_clean = predict_bert_sentiment(long_html_review, device="cpu", apply_cleaning=True, max_length=256)
    assert len(res_clean) == 1
    assert captured_lengths[-1] == 256
    assert "<br" not in captured_texts[-1]
    assert "&amp;" not in captured_texts[-1]

    # apply_cleaning=False preserves raw HTML tags
    monkeypatch.setattr(
        predictor_mod,
        "load_best_checkpoint",
        lambda *a, **kw: (_DummyBertClassifier(torch.tensor([[-1.0, 2.0]])), _CapturingTokenizer(), {}),
    )
    predict_bert_sentiment(long_html_review, device="cpu", apply_cleaning=False, max_length=256)
    assert "<br /><br />" in captured_texts[-1]


def test_baseline_inference_ignores_missing_calibration_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        predictor_mod,
        "load_best_checkpoint",
        lambda *a, **kw: (_DummyBertClassifier(torch.tensor([[-2.0, 2.0]])), _MockTokenizer(), {}),
    )
    res = predict_bert_sentiment(
        "Wonderful film.",
        device="cpu",
        use_calibration=False,
        scaler_path=tmp_path / "nonexistent_scaler.json",
        threshold_path=tmp_path / "nonexistent_threshold.json",
    )
    assert len(res) == 1
    assert res[0]["is_calibrated"] is False
    assert res[0]["temperature"] == pytest.approx(1.0)
    assert res[0]["applied_threshold"] == pytest.approx(0.50)


def test_calibrated_inference_with_real_repo_artifacts(monkeypatch: pytest.MonkeyPatch) -> None:
    assert predictor_mod.DEFAULT_TEMPERATURE_SCALER_PATH.is_file()
    assert predictor_mod.DEFAULT_SELECTED_THRESHOLD_PATH.is_file()

    logits = torch.tensor([[1.0, -1.0]], dtype=torch.float32)
    monkeypatch.setattr(
        predictor_mod,
        "load_best_checkpoint",
        lambda *a, **kw: (_DummyBertClassifier(logits), _MockTokenizer(), {}),
    )
    res = predict_bert_sentiment(
        "Not very engaging.",
        device="cpu",
        use_calibration=True,
    )
    out = res[0]
    expected_temp = 2.1930951897198234
    expected_pos = 1.0 / (1.0 + math.exp(2.0 / expected_temp))
    assert out["is_calibrated"] is True
    assert out["temperature"] == pytest.approx(expected_temp, rel=1e-6)
    assert out["applied_threshold"] == pytest.approx(0.43)
    assert out["positive_probability"] == pytest.approx(expected_pos, abs=1e-6)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple Silicon MPS unavailable")
def test_predict_bert_sentiment_mps_compatibility(monkeypatch: pytest.MonkeyPatch) -> None:
    logits = torch.tensor([[-1.5, 2.5]], dtype=torch.float32)
    monkeypatch.setattr(
        predictor_mod,
        "load_best_checkpoint",
        lambda *a, **kw: (_DummyBertClassifier(logits).to("mps"), _MockTokenizer(), {}),
    )
    res = predict_bert_sentiment("Fantastic direction.", device="mps", use_calibration=False)
    assert len(res) == 1
    out = res[0]
    assert out["label"] == 1
    assert math.isfinite(out["positive_probability"]) and 0.0 <= out["positive_probability"] <= 1.0
    assert out["negative_probability"] + out["positive_probability"] == pytest.approx(1.0, abs=1e-5)

