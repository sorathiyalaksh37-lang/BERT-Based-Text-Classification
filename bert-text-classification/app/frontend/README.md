# BERT Sentiment Intelligence — React Frontend

Modern React + Vite + TypeScript + Tailwind CSS dashboard for the calibrated IMDb BERT Sentiment Classification FastAPI backend (`app/backend/`).

## Tech Stack

- React 18 + TypeScript + Vite
- Tailwind CSS v4
- React Router (`react-router-dom`)
- Axios (`src/services/api.ts`)
- Recharts & Lucide React

## Folder Structure

```text
app/frontend/src/
├── components/   # Reusable UI cards, badges, and probability charts
├── config/       # API base URL, limits, and Phase 8 validation constants
├── hooks/        # useBackendStatus & session-only usePredictionHistory
├── layouts/      # Responsive sidebar + top bar DashboardLayout
├── pages/        # Dashboard, Single Review, Batch, Calibration, History, About
├── services/     # Typed Axios client (/api/v1/health, /model-info, /predict, /predict/batch)
├── types/        # TypeScript request/response interfaces
└── utils/        # Formatting helpers
```

## Setup & Development

1. Copy `.env.example` to `.env` if you need a custom backend URL (defaults to `http://127.0.0.1:8000`):
   ```bash
   cp .env.example .env
   ```
2. Install dependencies and start the Vite dev server:
   ```bash
   cd app/frontend
   npm install
   npm run dev
   ```
3. Start the FastAPI backend in another terminal (`--workers 1` for MPS safety):
   ```bash
   .venv/bin/uvicorn app.backend.main:app --host 127.0.0.1 --port 8000 --workers 1
   ```

## Type Check & Production Build

```bash
npm run typecheck
npm run build
```
