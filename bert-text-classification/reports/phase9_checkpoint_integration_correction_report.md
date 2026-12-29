# Phase 9 – Checkpoint Integration Audit & Correction Report

**Project:** BERT-Based Intelligent Text Classification System  
**Status:** Verified — Real Fine-Tuned BERT Checkpoint Intact & Active

---

## 1. Root Cause Investigation

1. **No demonstration checkpoint exists in the repository**: Searched the entire `bert-text-classification/` tree for `*demo*` and `*init_demo*` (`0` matches), and checked environment variables (`0` checkpoint overrides).
2. **Backend configuration already points to the real fine-tuned checkpoint**: `BackendSettings` in `app/backend/config.py` configures:
   - `checkpoint_dir = MODELS_DIR / "bert" / "best_checkpoint"`
   - `temperature_scaler_path = experiments/bert/phase8_calibration/temperature_scaling/temperature_scaler.json`
   - `selected_threshold_path = experiments/bert/phase8_calibration/threshold_optimization/selected_threshold.json`
3. **Why an initial Step 9.6 probe saw mismatched predictions**: On this macOS host, two pre-existing unrelated processes (`PID 42642` Anaconda `uvicorn` and `PID 75950` Python `3.14`) were already bound to port `8000`. When an earlier `uvicorn` launch failed to bind `127.0.0.1:8000` (`Errno 48: address already in use`), requests to `127.0.0.1:8000` hit that unrelated server instead of `app.backend.main:app`. Running our FastAPI backend on an available port (`8010`) with `VITE_BACKEND_URL=http://127.0.0.1:8010` routed Vite proxy traffic directly to our real fine-tuned BERT service.

---

## 2. Original Checkpoint Integrity Results (`models/bert/best_checkpoint/`)

All `7` files exist and match the original Phase 8 SHA-256 hashes identically:

| File | Size (bytes) | SHA-256 (Verified == Phase 8) |
|---|---:|---|
| `model.safetensors` | `437,958,648` | `91cc1b6a28c871d18ce5a45b18c9895421a1e99f29f1d73dbb0f929196ac7560` |
| `config.json` | `801` | `1ae079c71f440c8ac7cc0c807022a6cb773763a0cfad22608ae178c95d91743c` |
| `checkpoint_metadata.json` | `867` | `17b98c3a4c07b6dc8dea374f6ebfdfdece696983dcfa41dca6c55473edcaf20a` |
| `tokenizer.json` | `711,494` | `8b79639ec74b46604e730f505186eaafb1006d2fd00f2c4930d168bb7f894680` |
| `tokenizer_config.json` | `1,221` | `1f92c93d2e31974acffab86d48e80a9357acb18c68346c5472ef1d12c72d5d77` |
| `special_tokens_map.json` | `125` | `b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3` |
| `vocab.txt` | `231,508` | `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3` |

---

## 3. Actual Model Identity Verification (`CachedBertSentimentService`)

Verified directly on startup:
- **Model class**: `BertForSequenceClassification`
- **Architecture**: `hidden_size = 768`, `num_hidden_layers = 12`, `num_attention_heads = 12`, `num_labels = 2`
- **Tokenizer**: `vocab_size = 30522` (loaded from `models/bert/best_checkpoint/`)
- **Checkpoint metadata**: `best_epoch = 3`, `best_metric_value (val_f1) = 0.915423`
- **Calibration settings**: `temperature = 2.1930951897198234`, `selected_threshold = 0.43`

---

## 4. Real Prediction & Frontend Proxy Verification (`mps`)

Verified via `http://127.0.0.1:5173/api/v1` (Vite dev proxy → FastAPI `app.backend.main:app` on `127.0.0.1:8010`):
- **Positive review**: Calibrated `POSITIVE` (`pos=0.9526`, `conf=0.9526`) | Baseline `POSITIVE` (`pos=0.9986`, `conf=0.9986`)
- **Negative review**: Calibrated `NEGATIVE` (`pos=0.0509`, `conf=0.9491`) | Baseline `NEGATIVE` (`pos=0.0016`, `conf=0.9984`)
- **Ambiguous review**: Calibrated `NEGATIVE` (`pos=0.1316`, `conf=0.8684`) | Baseline `NEGATIVE` (`pos=0.0157`, `conf=0.9843`)
- **Batch (`3` reviews)**: `['POSITIVE', 'NEGATIVE', 'NEGATIVE']`

---

## 5. Regression & Build Results

- **Python / Backend suite** (`.venv/bin/python -m pytest tests/ app/backend/tests/ -q`): **`176 passed in 12.43s`** (`0` failed, `0` skipped).
- **Frontend TypeScript (`npm run typecheck`)**: `0` errors.
- **Frontend Build (`npm run build`)**: Built in `1.13s`.
- **Files modified**: None required in `src/` or `app/backend/` (only this report was created).
