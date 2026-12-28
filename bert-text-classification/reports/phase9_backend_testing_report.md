# Phase 9 – Step 9.4: Backend Testing, Reliability, and API Validation Report

**Project:** BERT-Based Intelligent Text Classification System  
**Component:** FastAPI Backend (`app/backend/`)  
**Status:** Passed (`176` project tests passing; `0` failures, `0` skipped)

---

## 1. Testing Strategy

1. **Automated Unit & Schema Validation Tests (`app/backend/tests/test_backend_api.py`)**: FastAPI `TestClient` with mocked classifier/tokenizer and temporary calibration fixtures to exercise request validation, HTTP status codes, single-load caching, shutdown cleanup, startup failure handling, and multi-threaded request execution.
2. **Live-Checkpoint Integration & Concurrency Verification**: `TestClient(create_app())` backed by the real `models/bert/best_checkpoint/` on Apple Silicon `mps` and Phase 8 calibration artifacts (`T = 2.1930951897198234`, `threshold = 0.43`), with SHA-256 verification before and after execution.
3. **Full Project Regression Suite**: `.venv/bin/python -m pytest tests/ app/backend/tests/ -v`.

---

## 2. API Validation Results (`422` & `503` Verification)

All invalid-input cases returned HTTP `422 Unprocessable Entity` with structured Pydantic validation errors:
- Empty text (`""`), whitespace-only text (`"   \t\n  "`), text > `10,000` chars
- Missing required fields (`{}` on `/api/v1/predict` and `/api/v1/predict/batch`)
- Unexpected extra fields (`extra="forbid"`)
- Invalid JSON body (`"{not valid json"`)
- Invalid `temperature` (`0.0`, `-1.5`) and `threshold` (`-0.1`, `1.1`)
- Empty batch (`[]`), batch containing invalid review (`["ok", "   "]`), batch > `64` items
- Unready service state (`model_loaded=False`): `/api/v1/health` returned `200` (`status="degraded"`), while `/api/v1/model-info` and `/api/v1/predict` returned `503 Service Unavailable`.

---

## 3. Real Checkpoint Inference Results (`mps`)

| Test Case | Sentiment | `positive_probability` | `confidence` | `temperature` | `threshold` | Latency (ms) |
|---|---|---:|---:|---:|---:|---:|
| Ambiguous (Calibrated) | `NEGATIVE` | `0.1316` | `0.8684` | `2.1931` | `0.43` | `365.494` *(warmup)* |
| Ambiguous (Baseline) | `NEGATIVE` | `0.0157` | `0.9843` | `1.0000` | `0.50` | `18.021` |
| Explicit Override (`T=1.5, thr=0.60`) | `NEGATIVE` | `0.0596` | `0.9404` | `1.5000` | `0.60` | `18.668` |
| HTML Review (`apply_cleaning=True`) | `POSITIVE` | `0.9514` | `0.9514` | `2.1931` | `0.43` | `162.857` |
| HTML Review (`apply_cleaning=False`) | `POSITIVE` | `0.9485` | `0.9485` | `2.1931` | `0.43` | `34.288` |
| Long ~680-word Review (truncated 256) | `POSITIVE` | `0.9290` | `0.9290` | `2.1931` | `0.43` | `29.081` |
| Batch Calibrated (`[pos, neg]`) | `['POSITIVE', 'NEGATIVE']` | — | — | `2.1931` | `0.43` | `37.400` total |
| Batch Baseline (`[pos, neg]`) | `['POSITIVE', 'NEGATIVE']` | — | — | `1.0000` | `0.50` | `9.656` total |

All probabilities were verified finite, in `[0, 1]`, and summing to `1.0` (`< 1e-5`).

---

## 4. Cached Model & Concurrency Results

- **Single-Load Caching**: Verified `load_best_checkpoint` and `load_calibration_settings` are each called exactly once during `lifespan` startup, repeated requests reuse the exact same `model` and `tokenizer` instances, and `shutdown()` releases `model` / sets `model_loaded=False`.
- **Concurrency (`mps`, 6 worker threads, 12 simultaneous `predict` + `health` pairs)**:
  - All `12` prediction requests (`200 OK`) and `12` health checks (`200 OK`, `status="ok"`) completed in **`110.75 ms`** with **`0` errors**, no MPS concurrency faults, and no corrupted responses.

---

## 5. Full Test Suite Results

- Command: `.venv/bin/python -m pytest tests/ app/backend/tests/ -v`
- Result: **`176 passed in 11.67s`** (`0` failed, `0` skipped), covering all Phase 1–8 tests (`153`) and Phase 9 backend API tests (`23`).
- **Checkpoint integrity**: All `7` files in `models/bert/best_checkpoint/` matched their SHA-256 hashes identically before and after verification.

---

## 6. Known Limitations

- Designed for single-worker Uvicorn (`--workers 1`) to avoid duplicating the ~`418 MB` MPS model across worker processes.
- First inference after startup incurs one-time MPS kernel warmup (~`365–606 ms`), after which single-review inference runs in ~`8–35 ms`.
