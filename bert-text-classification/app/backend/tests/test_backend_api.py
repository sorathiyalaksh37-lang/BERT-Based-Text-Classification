"""Unit and API tests for the FastAPI BERT sentiment backend.

Uses FastAPI ``TestClient`` and a lightweight mocked classifier/tokenizer so the
438 MB BERT checkpoint is never loaded during unit tests.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient

import app.backend.services.sentiment_service as svc_mod
from app.backend.config import BackendSettings
from app.backend.main import create_app
from app.backend.schemas import MAX_BATCH_SIZE, MAX_TEXT_CHARS, BatchPredictRequest, PredictRequest
from app.backend.services import CachedBertSentimentService


class _MockBertModel(torch.nn.Module):
    def __init__(self, logits_fn) -> None:
        super().__init__()
        self._dummy = torch.nn.Parameter(torch.zeros(1))
        self._logits_fn = logits_fn

    def forward(self, input_ids: torch.Tensor, **kwargs: torch.Tensor) -> SimpleNamespace:
        out = self._logits_fn(input_ids).to(input_ids.device)
        return SimpleNamespace(logits=out)


class _MockTokenizer:
    def __call__(self, texts, **kwargs):
        n = len(texts)
        return {
            "input_ids": [[101, 2023, 102] for _ in range(n)],
            "attention_mask": [[1, 1, 1] for _ in range(n)],
            "token_type_ids": [[0, 0, 0] for _ in range(n)],
        }


def _make_test_client(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    logits_tensor: torch.Tensor | None = None,
) -> TestClient:
    scaler_file = tmp_path / "temperature_scaler.json"
    thr_file = tmp_path / "selected_threshold.json"
    comp_file = tmp_path / "three_configuration_comparison.json"

    scaler_file.write_text(json.dumps({"temperature": 2.0, "is_fitted": True}), encoding="utf-8")
    thr_file.write_text(json.dumps({"selected_threshold": 0.43}), encoding="utf-8")
    comp_file.write_text(
        json.dumps(
            {
                "samples_evaluated": 4956,
                "summary_table": [{"configuration": "Config C", "f1": 0.917195}],
            }
        ),
        encoding="utf-8",
    )

    default_logits = logits_tensor if logits_tensor is not None else torch.tensor([[0.2, -0.2]])
    mock_model = _MockBertModel(lambda ids: default_logits[: ids.size(0)])

    monkeypatch.setattr(
        svc_mod,
        "load_best_checkpoint",
        lambda *a, **kw: (
            mock_model,
            _MockTokenizer(),
            {
                "model_name": "bert-base-uncased",
                "model_class": "BertForSequenceClassification",
                "best_epoch": 3,
                "num_labels": 2,
            },
        ),
    )

    settings = BackendSettings(
        checkpoint_dir=tmp_path,
        temperature_scaler_path=scaler_file,
        selected_threshold_path=thr_file,
        comparison_metrics_path=comp_file,
    )
    app = create_app(settings=settings)
    return TestClient(app)


def test_health_and_model_info_endpoints(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with _make_test_client(monkeypatch, tmp_path) as client:
        h = client.get("/api/v1/health")
        assert h.status_code == 200
        h_json = h.json()
        assert h_json["status"] == "ok"
        assert h_json["model_loaded"] is True
        assert h_json["calibration_loaded"] is True
        assert h_json["default_use_calibration"] is True
        # Ensure no internal filesystem paths are leaked
        assert str(tmp_path) not in h.text

        m = client.get("/api/v1/model-info")
        assert m.status_code == 200
        m_json = m.json()
        assert m_json["model_name"] == "bert-base-uncased"
        assert m_json["best_epoch"] == 3
        assert m_json["calibration_enabled_by_default"] is True
        assert m_json["default_temperature"] == pytest.approx(2.0)
        assert m_json["default_threshold"] == pytest.approx(0.43)
        assert m_json["validation_summary"]["samples_evaluated"] == 4956
        assert str(tmp_path) not in m.text


def test_predict_calibrated_default_and_baseline_toggle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Logits [0.2, -0.2] -> baseline pos_prob ~0.4013 (NEGATIVE); calibrated T=2.0, thr=0.43 pos_prob ~0.4502 (POSITIVE)
    with _make_test_client(monkeypatch, tmp_path) as client:
        r_cal = client.post("/api/v1/predict", json={"text": "A decent film."})
        assert r_cal.status_code == 200
        data_cal = r_cal.json()
        assert data_cal["is_calibrated"] is True
        assert data_cal["temperature"] == pytest.approx(2.0)
        assert data_cal["applied_threshold"] == pytest.approx(0.43)
        assert data_cal["label"] == 1
        assert data_cal["sentiment"] == "POSITIVE"
        assert data_cal["confidence"] == pytest.approx(data_cal["positive_probability"])

        r_base = client.post(
            "/api/v1/predict",
            json={"text": "A decent film.", "use_calibration": False},
        )
        assert r_base.status_code == 200
        data_base = r_base.json()
        assert data_base["is_calibrated"] is False
        assert data_base["temperature"] == pytest.approx(1.0)
        assert data_base["applied_threshold"] == pytest.approx(0.50)
        assert data_base["label"] == 0
        assert data_base["sentiment"] == "NEGATIVE"


def test_batch_predict_endpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    logits = torch.tensor([[-2.0, 2.0], [2.0, -2.0]], dtype=torch.float32)
    with _make_test_client(monkeypatch, tmp_path, logits_tensor=logits) as client:
        r = client.post(
            "/api/v1/predict/batch",
            json={"texts": ["Great movie!", "Terrible movie."]},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["count"] == 2
        assert body["results"][0]["sentiment"] == "POSITIVE"
        assert body["results"][1]["sentiment"] == "NEGATIVE"


@pytest.mark.parametrize(
    "endpoint,payload",
    [
        ("/api/v1/predict", {"text": ""}),
        ("/api/v1/predict", {"text": "   \t\n  "}),
        ("/api/v1/predict", {"text": "a" * (MAX_TEXT_CHARS + 1)}),
        ("/api/v1/predict", {"text": "Valid", "temperature": 0.0}),
        ("/api/v1/predict", {"text": "Valid", "temperature": -1.5}),
        ("/api/v1/predict", {"text": "Valid", "threshold": -0.1}),
        ("/api/v1/predict", {"text": "Valid", "threshold": 1.1}),
        ("/api/v1/predict/batch", {"texts": []}),
        ("/api/v1/predict/batch", {"texts": ["ok", "   "]}),
        ("/api/v1/predict/batch", {"texts": ["ok"] * (MAX_BATCH_SIZE + 1)}),
    ],
)
def test_validation_rejects_invalid_requests(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    endpoint: str,
    payload: dict,
) -> None:
    with _make_test_client(monkeypatch, tmp_path) as client:
        resp = client.post(endpoint, json=payload)
        assert resp.status_code == 422


def test_schema_validation_direct() -> None:
    req = PredictRequest(text="Great cinematography!")
    assert req.use_calibration is True
    breq = BatchPredictRequest(texts=["Good", "Bad"])
    assert breq.use_calibration is True


def test_api_error_handling_when_service_not_ready(tmp_path: Path) -> None:
    unloaded_svc = CachedBertSentimentService(BackendSettings(checkpoint_dir=tmp_path))
    app = create_app(service=unloaded_svc)
    # Prevent lifespan from calling startup() by using TestClient without context or mocking startup
    unloaded_svc.startup = lambda: None  # type: ignore[method-assign]
    with TestClient(app) as client:
        h = client.get("/api/v1/health")
        assert h.status_code == 200
        assert h.json()["status"] == "degraded"
        assert h.json()["model_loaded"] is False

        m = client.get("/api/v1/model-info")
        assert m.status_code == 503

        p = client.post("/api/v1/predict", json={"text": "Test review"})
        assert p.status_code == 503


def test_cached_model_and_calibration_loaded_once_across_requests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    scaler_file = tmp_path / "temperature_scaler.json"
    thr_file = tmp_path / "selected_threshold.json"
    scaler_file.write_text(json.dumps({"temperature": 2.0, "is_fitted": True}), encoding="utf-8")
    thr_file.write_text(json.dumps({"selected_threshold": 0.43}), encoding="utf-8")

    load_model_calls = 0
    load_cal_calls = 0
    mock_model = _MockBertModel(lambda ids: torch.tensor([[0.2, -0.2]]).repeat(ids.size(0), 1))

    def _counting_load_checkpoint(*args, **kwargs):
        nonlocal load_model_calls
        load_model_calls += 1
        return mock_model, _MockTokenizer(), {"model_name": "bert-base-uncased", "best_epoch": 3, "num_labels": 2}

    def _counting_load_cal(*args, **kwargs):
        nonlocal load_cal_calls
        load_cal_calls += 1
        return 2.0, 0.43

    monkeypatch.setattr(svc_mod, "load_best_checkpoint", _counting_load_checkpoint)
    monkeypatch.setattr(svc_mod, "load_calibration_settings", _counting_load_cal)

    settings = BackendSettings(
        checkpoint_dir=tmp_path,
        temperature_scaler_path=scaler_file,
        selected_threshold_path=thr_file,
        comparison_metrics_path=tmp_path / "missing_comp.json",
    )
    app = create_app(settings=settings)
    with TestClient(app) as client:
        for _ in range(4):
            r = client.post("/api/v1/predict", json={"text": "Repeated review"})
            assert r.status_code == 200
        # Explicit override test
        r_ovr = client.post(
            "/api/v1/predict",
            json={"text": "Override review", "use_calibration": True, "temperature": 1.0, "threshold": 0.50},
        )
        assert r_ovr.status_code == 200
        assert r_ovr.json()["temperature"] == pytest.approx(1.0)
        assert r_ovr.json()["applied_threshold"] == pytest.approx(0.50)
        assert r_ovr.json()["label"] == 0

        # Ensure model & calibration were loaded only once at startup
        assert load_model_calls == 1
        assert load_cal_calls == 1
        assert app.state.sentiment_service.model is mock_model

    # After lifespan exit, shutdown() clears model references
    assert app.state.sentiment_service.model_loaded is False
    assert app.state.sentiment_service.model is None


def test_startup_failure_propagates_clear_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        svc_mod,
        "load_best_checkpoint",
        lambda *a, **kw: (_ for _ in ()).throw(FileNotFoundError("Missing checkpoint")),
    )
    svc = CachedBertSentimentService(BackendSettings(checkpoint_dir=tmp_path))
    with pytest.raises(FileNotFoundError, match="Missing checkpoint"):
        svc.startup()


@pytest.mark.parametrize(
    "endpoint,payload",
    [
        ("/api/v1/predict", {}),
        ("/api/v1/predict", {"text": "Good movie", "unexpected_field": 123}),
        ("/api/v1/predict/batch", {}),
        ("/api/v1/predict/batch", {"texts": ["Good"], "unexpected_field": True}),
    ],
)
def test_validation_rejects_missing_and_extra_fields(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    endpoint: str,
    payload: dict,
) -> None:
    with _make_test_client(monkeypatch, tmp_path) as client:
        resp = client.post(endpoint, json=payload)
        assert resp.status_code == 422


def test_invalid_json_returns_422(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with _make_test_client(monkeypatch, tmp_path) as client:
        resp = client.post(
            "/api/v1/predict",
            content="{not valid json",
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 422


def test_concurrent_requests_and_health_responsiveness(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    def _dynamic_logits(ids: torch.Tensor) -> torch.Tensor:
        return torch.tensor([[0.2, -0.2]]).repeat(ids.size(0), 1)

    scaler_file = tmp_path / "temperature_scaler.json"
    thr_file = tmp_path / "selected_threshold.json"
    scaler_file.write_text(json.dumps({"temperature": 2.0, "is_fitted": True}), encoding="utf-8")
    thr_file.write_text(json.dumps({"selected_threshold": 0.43}), encoding="utf-8")

    mock_model = _MockBertModel(_dynamic_logits)
    monkeypatch.setattr(
        svc_mod,
        "load_best_checkpoint",
        lambda *a, **kw: (mock_model, _MockTokenizer(), {"model_name": "bert-base-uncased", "best_epoch": 3, "num_labels": 2}),
    )
    settings = BackendSettings(
        checkpoint_dir=tmp_path,
        temperature_scaler_path=scaler_file,
        selected_threshold_path=thr_file,
        comparison_metrics_path=tmp_path / "missing_comp.json",
    )
    app = create_app(settings=settings)
    with TestClient(app) as client:
        def _run_predict(idx: int):
            r = client.post("/api/v1/predict", json={"text": f"Concurrent review {idx}"})
            h = client.get("/api/v1/health")
            return r.status_code, r.json()["sentiment"], h.status_code, h.json()["status"]

        with ThreadPoolExecutor(max_workers=6) as pool:
            outcomes = list(pool.map(_run_predict, range(12)))

        for p_code, sentiment, h_code, h_status in outcomes:
            assert p_code == 200
            assert sentiment in ("POSITIVE", "NEGATIVE")
            assert h_code == 200
            assert h_status == "ok"


class _ExplainMockBert(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = torch.nn.Embedding(16, 8)
        self.head = torch.nn.Linear(8, 2)

    def get_input_embeddings(self) -> torch.nn.Embedding:
        return self.emb

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: torch.Tensor,
    ) -> SimpleNamespace:
        x = inputs_embeds if inputs_embeds is not None else self.emb(input_ids)
        pooled = x.mean(dim=1)
        return SimpleNamespace(logits=self.head(pooled))


class _ExplainMockTokenizer:
    all_special_tokens = ["[CLS]", "[SEP]", "[PAD]"]

    def __call__(self, text: str, truncation: bool = True, max_length: int = 256, **kwargs):
        words = text.split()
        # Simulate WordPiece split on "fantastic" -> ["fant", "##astic"]
        tokens = ["[CLS]"]
        for w in words:
            if w.lower() == "fantastic":
                tokens.extend(["fant", "##astic"])
            else:
                tokens.append(w.lower())
        tokens.append("[SEP]")
        if truncation:
            tokens = tokens[:max_length]
        self._last_tokens = tokens
        ids = [(i % 12) + 3 for i in range(len(tokens))]
        return {
            "input_ids": ids,
            "attention_mask": [1] * len(ids),
            "token_type_ids": [0] * len(ids),
        }

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return self._last_tokens[: len(ids)]


def test_explain_endpoint_calibrated_baseline_and_validation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    scaler_file = tmp_path / "temperature_scaler.json"
    thr_file = tmp_path / "selected_threshold.json"
    scaler_file.write_text(json.dumps({"temperature": 2.0, "is_fitted": True}), encoding="utf-8")
    thr_file.write_text(json.dumps({"selected_threshold": 0.43}), encoding="utf-8")

    mock_model = _ExplainMockBert()
    mock_tok = _ExplainMockTokenizer()
    monkeypatch.setattr(
        svc_mod,
        "load_best_checkpoint",
        lambda *a, **kw: (
            mock_model.to(kw.get("device", "cpu")),
            mock_tok,
            {"model_name": "bert-base-uncased", "best_epoch": 3, "num_labels": 2},
        ),
    )
    settings = BackendSettings(
        checkpoint_dir=tmp_path,
        temperature_scaler_path=scaler_file,
        selected_threshold_path=thr_file,
        comparison_metrics_path=tmp_path / "missing_comp.json",
    )
    app = create_app(settings=settings)
    with TestClient(app) as client:
        # Calibrated IG explanation with WordPiece merging & special-token exclusion
        r_cal = client.post(
            "/api/v1/explain",
            json={"text": "A fantastic movie", "use_calibration": True, "method": "integrated_gradients", "n_steps": 4},
        )
        assert r_cal.status_code == 200
        body = r_cal.json()
        assert body["is_calibrated"] is True
        assert body["temperature"] == pytest.approx(2.0)
        assert body["applied_threshold"] == pytest.approx(0.43)
        assert body["method"] == "integrated_gradients"
        token_strs = [t["token"] for t in body["tokens"]]
        assert "[CLS]" not in token_strs and "[SEP]" not in token_strs
        assert "fantastic" in token_strs
        assert all(isinstance(t["score"], float) for t in body["tokens"])
        assert "not proof of causal reasoning" in body["limitation_note"]

        # Baseline gradient_x_input explanation
        r_base = client.post(
            "/api/v1/explain",
            json={"text": "A terrible movie", "use_calibration": False, "method": "gradient_x_input"},
        )
        assert r_base.status_code == 200
        b_body = r_base.json()
        assert b_body["is_calibrated"] is False
        assert b_body["temperature"] == pytest.approx(1.0)
        assert b_body["applied_threshold"] == pytest.approx(0.50)

        # Validation errors: empty, whitespace, unsupported method
        assert client.post("/api/v1/explain", json={"text": ""}).status_code == 422
        assert client.post("/api/v1/explain", json={"text": "   "}).status_code == 422
        assert (
            client.post("/api/v1/explain", json={"text": "Valid", "method": "attention_weights"}).status_code
            == 422
        )
