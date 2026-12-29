# Project Handoff Guide — BERT IMDb Sentiment Classification

Practical quick-start guide for running, testing, and troubleshooting the application locally on macOS (Apple Silicon MPS or CPU).

---

## 1. Required Model & Calibration Artifacts

Ensure these files exist locally (excluded from Git via `.gitignore`):
- **Fine-tuned BERT checkpoint** (`models/bert/best_checkpoint/`): `model.safetensors` (`437.96 MB`), `config.json`, `checkpoint_metadata.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `vocab.txt`.
- **Phase 8 calibration JSONs**:
  - `experiments/bert/phase8_calibration/temperature_scaling/temperature_scaler.json` (`T = 2.1930951897198234`)
  - `experiments/bert/phase8_calibration/threshold_optimization/selected_threshold.json` (`selected_threshold = 0.43`)

---

## 2. Starting the Backend (FastAPI)

From `bert-text-classification/`:

```bash
.venv/bin/uvicorn app.backend.main:app --host 127.0.0.1 --port 8000 --workers 1
```

> **Note:** Always use `--workers 1` on Apple Silicon MPS to avoid duplicating the ~418 MB model across processes. If port `8000` is in use on your machine, use another port (e.g., `--port 8010`).

---

## 3. Starting the Frontend (React + Vite)

From `bert-text-classification/app/frontend/`:

```bash
npm install
npm run dev
```

If the backend is on a non-default port (e.g. `8010`):
```bash
VITE_BACKEND_URL=http://127.0.0.1:8010 npm run dev
```

Open `http://127.0.0.1:5173/`.

---

## 4. Testing the API & Full Regression Suite

```bash
# Health check
curl -s http://127.0.0.1:8000/api/v1/health

# Calibrated prediction
curl -s -X POST http://127.0.0.1:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I absolutely loved this movie. The acting was wonderful."}'

# Explainability
curl -s -X POST http://127.0.0.1:8000/api/v1/explain \
  -H "Content-Type: application/json" \
  -d '{"text": "I absolutely loved this movie. The acting was wonderful."}'

# Full automated test suite (177 tests)
cd bert-text-classification
.venv/bin/python -m pytest tests/ app/backend/tests/ -q

# Frontend checks
cd app/frontend && npm run typecheck && npm run build
```

---

## 5. Common Troubleshooting

- **`Errno 48: address already in use` on port 8000**: Check `lsof -i :8000` and run Uvicorn on `--port 8010` with `VITE_BACKEND_URL=http://127.0.0.1:8010`.
- **Frontend shows `Backend Offline`**: Confirm Uvicorn is running and `/api/v1/health` returns `"status": "ok"`.
- **`503 Service Unavailable`**: Checkpoint or calibration JSON files are missing at `models/bert/best_checkpoint/` or `experiments/bert/phase8_calibration/`.
