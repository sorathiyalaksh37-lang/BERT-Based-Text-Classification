# Phase 9 – Step 9.6: Frontend & Backend Integration Report

**Project:** BERT-Based Intelligent Text Classification System  
**Phase:** Phase 9 – Step 9.6: Live React Frontend & FastAPI Backend Integration  
**Status:** API Proxy, Build, and Regression Verified (Interactive Chrome DevTools automation blocked by missing Chrome remote debugging)

---

## 1. Integration Architecture

- **Frontend (`app/frontend/`)**: Vite + React 18 + TypeScript + Tailwind CSS v4 + React Router + Axios + Recharts + Lucide React.
- **Proxy & Base URL**:
  - `src/config/constants.ts` normalizes `VITE_API_BASE_URL` (default empty in `.env.example` so development uses relative `/api/v1` via Vite's `/api` proxy without duplicating `/api/v1`).
  - `vite.config.ts` proxies `/api` to `process.env.VITE_BACKEND_URL ?? 'http://127.0.0.1:8000'`.
- **Code Splitting**: `src/App.tsx` uses `React.lazy` + `Suspense` for all 6 routes (`DashboardPage`, `SingleReviewPage`, `BatchAnalyzerPage`, `CalibrationInsightsPage`, `HistoryPage`, `AboutModelPage`), splitting the production JS bundle into per-route chunks (`3.17–7.93 kB` per page).

---

## 2. Live Vite Proxy → FastAPI Verification

Verified end-to-end HTTP requests from `http://127.0.0.1:5173/api/v1` (Vite dev server) proxied to the live FastAPI backend running `models/bert/best_checkpoint/` on Apple Silicon `mps`:

- **`GET /api/v1/health`**: `200 OK` — `{'status': 'ok', 'model_loaded': True, 'calibration_loaded': True, 'device': 'mps', 'default_use_calibration': True}`.
- **`GET /api/v1/model-info`**: `200 OK` — `bert-base-uncased`, `BertForSequenceClassification`, `best_epoch=3`, `default_temperature=2.1930951897198234`, `default_threshold=0.43`.
- **`POST /api/v1/predict`** (Calibrated vs. Baseline):
  - Positive review: Calibrated `POSITIVE` (`pos=0.9526`, `conf=0.9526`, `T=2.1931`, `thr=0.43`) vs. Baseline `POSITIVE` (`pos=0.9986`, `conf=0.9986`, `T=1.0`, `thr=0.50`).
  - Negative review: Calibrated `NEGATIVE` (`pos=0.0509`, `conf=0.9491`, `T=2.1931`, `thr=0.43`) vs. Baseline `NEGATIVE` (`pos=0.0016`, `conf=0.9984`, `T=1.0`, `thr=0.50`).
  - Ambiguous review: Calibrated `NEGATIVE` (`pos=0.1316`, `conf=0.8684`, `T=2.1931`, `thr=0.43`) vs. Baseline `NEGATIVE` (`pos=0.0157`, `conf=0.9843`, `T=1.0`, `thr=0.50`).
- **`POST /api/v1/predict/batch`** (`3` reviews): `200 OK` — `count=3`, `['POSITIVE', 'NEGATIVE', 'NEGATIVE']`, `total_latency_ms=359.486`.
- **Error Handling**: Whitespace-only review `{"text": "   "}` returned `422 Unprocessable Entity`.

*(Note: During testing, pre-existing unrelated processes were already bound to port `8000` on the host, so live proxy verification used `VITE_BACKEND_URL=http://127.0.0.1:8010`.)*

---

## 3. Build & Regression Test Results

- **Frontend TypeScript (`npm run typecheck`)**: `0` errors.
- **Frontend Production Build (`npm run build`)**: Built in `1.12s` (`dist/index.html` `0.52 kB`, `index-BRH-O8Rq.css` `26.19 kB`, main chunk `248.28 kB`, Recharts chunk `389.29 kB`, per-page chunks `3.17–7.93 kB`).
- **Backend & Full Project Test Suite (`.venv/bin/python -m pytest tests/ app/backend/tests/ -q`)**: **`176 passed in 13.97s`** (`0` failed, `0` skipped).

---

## 4. Browser Testing Status & Limitations

- **Browser DevTools Automation**: Blocked because Chrome remote debugging (`DevToolsActivePort`) was not enabled on the host (`chrome_devtools` MCP returned `ENOENT`). Consequently, interactive browser DOM/viewport checks (mobile drawer at `375px`, browser console inspection, and `sessionStorage` reload persistence) were verified by code inspection and TypeScript compilation rather than live Chrome DevTools clicks.
- **Port `8000` Conflict**: Host port `8000` had pre-existing processes listening; running the backend on a free port with `VITE_BACKEND_URL` avoids collisions.
- **Safety**: BERT was not retrained, `models/bert/best_checkpoint/` and Phase 8 calibration artifacts were not modified, and the official IMDb test dataset was not accessed.
