# BERT Sentiment Classification — FastAPI Backend

FastAPI service that loads the fine-tuned `bert-base-uncased` checkpoint (`models/bert/best_checkpoint/`) and Phase 8 calibration artifacts (`temperature_scaler.json`, `selected_threshold.json`) **once at startup** via FastAPI `lifespan`.

## Architecture Highlights

- **Startup Caching (`CachedBertSentimentService`)**: Loads `models/bert/best_checkpoint/` (`load_best_checkpoint()`), `temperature_scaler.json` (`T = 2.1930951897198234`), and `selected_threshold.json` (`0.43`) **once** during FastAPI `lifespan` startup and reuses the same in-memory model/tokenizer across all requests.
- **Calibrated by Default**: `use_calibration` defaults to `true` (`T = 2.1930951897198234`, `threshold = 0.43`), with optional per-request toggling (`use_calibration: false` for baseline `T = 1.0`, `threshold = 0.50`) or explicit `temperature` / `threshold` overrides.
- **Concurrency & Device Safety**: Auto-selects Apple Silicon `mps` (or `cpu` fallback), runs under `torch.inference_mode()` with a `threading.Lock`, and uses a single Uvicorn worker (`--workers 1`).
- **Validation**: Rejects empty/whitespace-only reviews, enforces a `10,000`-character limit per review and a `64`-review limit per batch, and validates finite `temperature > 0` and `threshold in [0, 1]`.

## Running the Backend Locally

From `bert-text-classification/`:

```bash
.venv/bin/uvicorn app.backend.main:app --host 127.0.0.1 --port 8000 --workers 1
```

### Quick `curl` Examples

```bash
curl -s http://127.0.0.1:8000/api/v1/health
curl -s http://127.0.0.1:8000/api/v1/model-info
curl -s -X POST http://127.0.0.1:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I absolutely loved this movie. The acting was excellent and the story was wonderful."}'
```

Optional environment variable:
- `BACKEND_CORS_ORIGINS` (comma-separated origins; defaults to `http://localhost:5173,http://127.0.0.1:5173`).

## API Endpoints

### `GET /api/v1/health`
Returns readiness status (`ok` / `degraded`), `model_loaded`, `calibration_loaded`, `device`, and `default_use_calibration`.

### `GET /api/v1/model-info`
Returns model name, architecture class, best epoch, max sequence length, label mapping, default calibration parameters, and Phase 8 validation summary.

### `POST /api/v1/predict`
Request body:
```json
{
  "text": "The movie was fantastic. The acting was excellent!",
  "use_calibration": true,
  "apply_cleaning": true,
  "temperature": null,
  "threshold": null
}
```
Response body:
```json
{
  "label": 1,
  "sentiment": "POSITIVE",
  "negative_probability": 0.0535,
  "positive_probability": 0.9465,
  "confidence": 0.9465,
  "logits": [-2.8811, 3.4193],
  "is_calibrated": true,
  "temperature": 2.1930951897198234,
  "applied_threshold": 0.43,
  "latency_ms": 18.4
}
```

### `POST /api/v1/predict/batch`
Request body:
```json
{
  "texts": ["Great film!", "Terrible film."],
  "use_calibration": true,
  "apply_cleaning": true
}
```
Response body includes `count`, `results` (list of single prediction objects), and `total_latency_ms`.

### `POST /api/v1/explain`
Request body:
```json
{
  "text": "I absolutely loved this movie. The acting was excellent!",
  "use_calibration": true,
  "method": "integrated_gradients",
  "n_steps": 16
}
```
Response body includes `sentiment`, `positive_probability`, `negative_probability`, `confidence`, `tokens` (`token`, `score`, `contribution`), `top_positive_tokens`, `top_negative_tokens`, `truncated`, `latency_ms`, and `limitation_note`.

## Running Backend Tests

```bash
.venv/bin/python -m pytest app/backend/tests/ -v
```
