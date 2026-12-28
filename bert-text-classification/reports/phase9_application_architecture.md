# Phase 9 – Step 9.1: BERT Sentiment Classification Application Architecture & Plan

**Project:** BERT-Based Intelligent Text Classification System  
**Phase:** Phase 9 – Full-Stack Web Application (FastAPI + React/Vite/TypeScript)  
**Status:** Audit & Planning Only (No implementation code written yet)

---

## 1. Existing Project Architecture

Under `bert-text-classification/`:
- `src/config/settings.py`: Centralized paths (`PROJECT_ROOT`, `MODELS_DIR`, `EXPERIMENTS_DIR`, `REPORTS_DIR`) and label constants (`NEGATIVE_LABEL=0`, `POSITIVE_LABEL=1`).
- `src/preprocessing/text_cleaner.py`: Conservative `clean_text()` (strips HTML tags/entities, normalizes Windows-1252 control bytes, collapses whitespace while preserving contractions, negations, and casing).
- `src/models/bert/`: `bert_config.py`, `tokenization.py`, `dataset.py`, `data_loader.py`, `model.py`, `trainer.py`, `checkpointing.py` (`load_best_checkpoint()`), `predictor.py` (`load_calibration_settings()`, `extract_logits_and_predictions()`, `predict_bert_sentiment()`).
- `src/evaluation/calibration.py`: `TemperatureScaler`, ECE/MCE/Brier/LogLoss metrics, threshold sweep, and comparison utilities.
- `app/`: Currently empty (`.gitkeep` only) — no backend or frontend implementation exists yet.
- `tests/`: `20` test files (`153 passed`).

---

## 2. Current Inference Pipeline (`src/models/bert/predictor.py`)

`predict_bert_sentiment()` currently performs:
1. Optional loading of `temperature_scaler.json` and `selected_threshold.json` via `load_calibration_settings()` when `use_calibration=True` (default `False` for backward compatibility).
2. Text preprocessing via `clean_text()` when `apply_cleaning=True`.
3. Checkpoint loading via `load_best_checkpoint(checkpoint_dir, device=target_device)` **on every call**.
4. Chunked dynamic tokenization via `tokenize_batch(..., max_length=256, padding="dynamic")`.
5. Forward pass under `torch.inference_mode()`: `logits / eff_temperature` → `torch.softmax(..., dim=-1)` → `int(positive_probability >= eff_threshold)`.
6. Returns per-review dict with `label`, `sentiment`, `negative_probability`, `positive_probability`, `confidence` (predicted class probability), `logits`, `is_calibrated`, `temperature`, `applied_threshold`.

---

## 3. Available Model & Calibration Artifacts

- **Trained Checkpoint**: `models/bert/best_checkpoint/` (`7` files: `model.safetensors` `437.96 MB`, `config.json`, `checkpoint_metadata.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `vocab.txt`; Epoch `3`, `val_f1=0.915423`).
- **Temperature Scaler**: `experiments/bert/phase8_calibration/temperature_scaling/temperature_scaler.json` (`T = 2.1930951897198234`).
- **Selected Threshold**: `experiments/bert/phase8_calibration/threshold_optimization/selected_threshold.json` (`selected_threshold = 0.43`).
- **Phase 8 Comparison Artifacts**: `experiments/bert/phase8_calibration/model_comparison/three_configuration_comparison.json` and `experiments/bert/phase8_calibration/evaluation/calibration_comparison.json` (useful for a `/model-info` or `/metrics` endpoint).

---

## 4. Environment & Dependency Compatibility

Verified in `.venv` and host environment:
- **Python**: `3.11.15` (macOS arm64, Apple Silicon MPS available).
- **Backend packages already installed in `.venv`**: `fastapi==0.168.5`, `uvicorn==0.58.0`, `pydantic==2.14.4`, `starlette==1.11.2`, `httpx==0.29.0`, `python-multipart==0.0.37`, `torch==2.16.0`, `transformers==4.57.6`.
  - **Compatibility note**: FastAPI `0.168.5` + Pydantic `2.14.4` use Pydantic v2 (`model_config`, `@field_validator`, `lifespan` context manager instead of deprecated `@app.on_event("startup")`).
  - **PyTorch / MPS note**: Run inference inside a single-worker Uvicorn process (`workers=1`) with `torch.inference_mode()` and a thread lock/executor if async endpoints are used, avoiding multi-process MPS memory duplication (~418 MB weights per process).
- **Frontend toolchain already installed**: `node v25.4.0`, `npm 11.7.0`.

---

## 5. Recommended Backend & Frontend Folder Structure

```text
bert-text-classification/
└── app/
    ├── backend/
    │   ├── __init__.py
    │   ├── main.py              # FastAPI app, lifespan model loading, CORS, routers
    │   ├── config.py            # Paths, CORS origins, max batch size, text limits
    │   ├── schemas.py           # Pydantic v2 request/response models
    │   ├── service.py           # CachedBertSentimentService (singleton model + calibration)
    │   └── routers/
    │       ├── __init__.py
    │       ├── health.py        # GET /api/v1/health
    │       ├── predict.py       # POST /api/v1/predict, POST /api/v1/predict/batch
    │       └── model_info.py    # GET /api/v1/model-info
    └── frontend/                # React + Vite + TypeScript + Tailwind + Recharts + Lucide
        ├── package.json
        ├── vite.config.ts       # Dev proxy /api -> http://127.0.0.1:8000
        ├── tsconfig.json
        ├── index.html
        └── src/
            ├── main.tsx
            ├── App.tsx
            ├── api/client.ts    # Typed fetch wrappers for FastAPI endpoints
            ├── types/sentiment.ts
            └── components/
                ├── ReviewAnalyzer.tsx
                ├── BatchAnalyzer.tsx
                ├── CalibrationPanel.tsx
                ├── ConfidenceCharts.tsx
                └── ModelOverviewCard.tsx
```

---

## 6. Safe Model Loading, Caching & Calibrated Default Strategy

1. **Avoid per-request checkpoint reloads**: Implement `CachedBertSentimentService` in `app/backend/service.py` (initialized once in FastAPI's `lifespan` context manager and stored on `app.state.sentiment_service`). It calls `load_best_checkpoint()` and `load_calibration_settings()` **once at startup**, keeping `(model, tokenizer, device, temperature, selected_threshold)` resident in memory.
2. **Do not modify `predict_bert_sentiment()`**: Reuse `clean_text()`, `tokenize_batch()`, `load_best_checkpoint()`, and `load_calibration_settings()` directly in `CachedBertSentimentService` (or extract a small shared helper `predict_with_loaded_model(...)` in `predictor.py` only if desired later while keeping `predict_bert_sentiment()` 100% backward-compatible).
3. **Calibrated inference by default**: Backend schemas default `use_calibration: bool = True` (using `T = 2.1930951897198234` and `threshold = 0.43`), while allowing per-request toggling (`use_calibration: false` for baseline `T=1.0, thr=0.50` comparison) or optional `temperature` / `threshold` overrides.

---

## 7. Proposed API Endpoints

| Method | Path | Request / Purpose | Response Highlights |
|---|---|---|---|
| `GET` | `/api/v1/health` | Service & model readiness check | `status`, `model_loaded`, `device`, `checkpoint_dir`, `calibration_loaded` |
| `GET` | `/api/v1/model-info` | Architecture, calibration & Phase 8 validation metrics | `model_name`, `best_epoch`, `temperature`, `selected_threshold`, `validation_metrics` (Config A/B/C) |
| `POST` | `/api/v1/predict` | Single review `{text, use_calibration=true, apply_cleaning=true, temperature?, threshold?}` | `label`, `sentiment`, `negative_probability`, `positive_probability`, `confidence`, `logits`, `is_calibrated`, `temperature`, `applied_threshold`, `latency_ms` |
| `POST` | `/api/v1/predict/batch` | Batch `{texts: list[str], ...}` (capped, e.g., max 64 reviews) | `count`, `results: list[PredictionResponse]`, `total_latency_ms` |

---

## 8. Proposed UI Features (React + Vite + TypeScript)

- **Single Review Analyzer**: Textarea with sample IMDb positive/negative/mixed presets, toggle for **Calibrated (`T=2.19, thr=0.43`)** vs. **Baseline (`T=1.0, thr=0.50`)**, side-by-side comparison mode, sentiment badge, confidence gauge, and Recharts probability bar chart.
- **Batch Review Analyzer**: Multi-line or CSV review input, sortable results table with confidence/sentiment filtering, and summary sentiment distribution chart (Recharts).
- **Calibration & Model Insights Tab**: Displays `bert-base-uncased` metadata, temperature scaling impact (`ECE 0.0754 → 0.0525`, `Log Loss 0.3761 → 0.2454`), and Config A/B/C validation metrics (explicitly labeled validation-only).

---

## 9. Dependencies Required

- **Backend**: No new Python packages required — `fastapi`, `uvicorn`, `pydantic`, `httpx`, `torch`, `transformers` are already installed in `.venv`.
- **Frontend (`app/frontend/package.json`)** (to be installed in a later frontend step): `react`, `react-dom`, `recharts`, `lucide-react`, `tailwindcss` (plus `@tailwindcss/vite` or PostCSS), `typescript`, `vite`, `@types/react`, `@types/react-dom`.

---

## 10. Security, Validation & Risk Mitigation

- **Input validation (Pydantic v2)**: Reject empty/whitespace-only strings, enforce max text length (e.g., `10,000` chars) and max batch size (e.g., `64` items), validate `temperature > 0` and `0 <= threshold <= 1`.
- **CORS**: Restrict `allow_origins` to local Vite dev origins (`http://localhost:5173`, `http://127.0.0.1:5173`) via `app/backend/config.py`.
- **No model mutation / no test data**: Service opens checkpoint and JSON artifacts read-only; never touches IMDb test files.
- **Risks & Mitigations**:
  - *MPS thread-safety / memory*: Guard model forward pass with an `asyncio.Lock` or `threading.Lock` and run Uvicorn with `workers=1`.
  - *Event-loop blocking*: Run synchronous PyTorch inference inside `anyio.to_thread.run_sync` (or FastAPI sync `def` route handlers) so `/health` stays responsive.
  - *Large checkpoint startup time*: Load via `lifespan` so startup readiness is deterministic and testable with `TestClient` + mocked service.

---

## 11. Step-by-Step Phase 9 Implementation Plan

1. **Step 9.2 – Backend Core & Model Service**: Create `app/backend/config.py`, `schemas.py`, and `service.py` (`CachedBertSentimentService` with `lifespan` startup caching and calibrated defaults).
2. **Step 9.3 – FastAPI Endpoints & API Tests**: Implement `health.py`, `predict.py`, `model_info.py`, `main.py`, and `tests/test_api.py` using FastAPI `TestClient` (mocked service for unit tests + real-checkpoint smoke check).
3. **Step 9.4 – Frontend Scaffold & UI**: Initialize Vite + React + TypeScript + Tailwind CSS + Recharts + Lucide React under `app/frontend/`, wire `/api/v1` proxy, and build Single Review, Batch, and Calibration Insights views.
4. **Step 9.5 – End-to-End Verification & Docs**: Verify live FastAPI + React integration, run full `pytest`, confirm checkpoint SHA-256 integrity, and document run instructions.
