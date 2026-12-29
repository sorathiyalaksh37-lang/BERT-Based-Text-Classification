# BERT-Based Intelligent Text Classification System

An end-to-end, calibrated NLP sentiment analysis system benchmarking classical machine learning baselines against a fine-tuned `bert-base-uncased` transformer on the Stanford IMDb Large Movie Review Dataset, served via a cached FastAPI backend with Integrated Gradients explainability and a React + TypeScript analytics dashboard.

---

## Project Overview & Problem Statement

Given an unstructured English movie review, predict its binary sentiment (**`0 = NEGATIVE`**, **`1 = POSITIVE`**) with well-calibrated probability estimates and token-level attribution explanations.

Movie reviews vary widely in length, tone, negation, and mixed sentiment. While TF-IDF linear models provide strong lightweight baselines, fine-tuned contextual transformers (`bert-base-uncased`) capture long-range semantics—and post-hoc **temperature scaling** + **threshold optimization** mitigate neural network overconfidence without sacrificing accuracy.

## Key Objectives

- Build a reproducible, leakage-safe NLP pipeline from raw IMDb text to production inference.
- Compare TF-IDF baselines (Logistic Regression, Multinomial Naive Bayes, Linear SVM) against fine-tuned `bert-base-uncased`.
- Calibrate predicted probabilities via temperature scaling and tune the decision threshold on validation data.
- Explain individual predictions via pure PyTorch Integrated Gradients without modifying model weights.
- Serve cached inference through FastAPI and an interactive React + TypeScript + Recharts dashboard.

---

## Dataset & Preprocessing

- **Dataset**: Official Stanford IMDb Large Movie Review Dataset (`aclImdb_v1.tar.gz`, `25,000` labeled train / `25,000` labeled test; `train/unsup` excluded).
- **Leakage & Deduplication (Phase 3–4)**:
  - Removed within-train exact duplicates and excluded `123` exact train–test overlapping reviews, yielding `24,781` leakage-safe cleaned training reviews.
  - Stratified 80/20 development split: **`19,823` training** / **`4,956` validation** (`random_state=42`).
  - **Official IMDb test dataset (`25,000` reviews) remains untouched** across Phases 4–9.
- **Conservative Text Cleaning (`src/preprocessing/text_cleaner.py`)**: Strips HTML tags (`<br />`), decodes HTML entities (`&amp;`, `&#39;`), normalizes legacy Windows-1252 bytes, and collapses redundant whitespace while preserving contractions, negations, punctuation, and casing.

---

## Model Architecture & Training Configuration

- **Model**: `bert-base-uncased` (`BertForSequenceClassification`, `12` layers, `768` hidden size, `12` heads, `vocab_size = 30,522`, `num_labels = 2`).
- **Full Fine-Tuning**: Fine-tuned **all `109,483,778` (~109 million) parameters** (`100%` trainable: `109,482,240` BERT encoder + pooler + `1,538` classification head).
- **Training Setup**: `3` epochs, AdamW (`lr = 2e-5`, `weight_decay = 0.01`), linear warmup (`warmup_ratio = 0.1`), `max_length = 256`, effective batch size `16`, `float32`, `seed = 42`.
- **Best Checkpoint**: Epoch `3` (`models/bert/best_checkpoint/model.safetensors`, `437,958,648` bytes).

---

## Validation Evaluation & Calibration Results (`4,956` Validation Samples)

> **Note:** All metrics below are measured on the `4,956`-sample IMDb validation split. The official test set has not been evaluated.

| Configuration | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | ECE (15 bins) | Brier Score | Log Loss / NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Config A — Original BERT (`T=1.0, thr=0.50`)** | `0.914245` | `0.906940` | `0.924066` | `0.915423` | `0.971531` | `0.971285` | `0.075429` | `0.079007` | `0.376055` |
| **Config B — Temp-Scaled (`T=2.1931, thr=0.50`)** | `0.914245` | `0.906940` | `0.924066` | `0.915423` | `0.971531` | `0.971286` | `0.052465` | `0.069166` | `0.245389` |
| **Config C — Temp-Scaled + Opt Thr (`T=2.1931, thr=0.43`)** | `0.915658` | `0.904650` | `0.930092` | `0.917195` | `0.971531` | `0.971286` | `0.052465` | `0.069166` | `0.245389` |

- **Temperature Scaling (`T = 2.1930951897198234`)**: Reduced ECE (`-0.022964`), Brier score (`-0.009842`), Log Loss (`-0.130665`), and high-confidence errors (`conf >= 0.95`: `314 → 14`; `conf >= 0.99`: `219 → 0`).
- **Threshold Optimization (`0.43`)**: Maximized validation F1 (`0.915423 → 0.917195`) without altering probability calibration.
- **Explainability**: Pure PyTorch **Integrated Gradients** (`n_steps=16`) and **Gradient × Input** over BERT `inputs_embeds` with WordPiece `##` merging and `[CLS]`/`[SEP]`/`[PAD]` filtering.

---

## Application Architecture & Features

- **Backend (`app/backend/`)**: FastAPI + Pydantic v2 + Uvicorn (`--workers 1` for Apple Silicon MPS). `CachedBertSentimentService` loads `models/bert/best_checkpoint/` and Phase 8 calibration JSONs **once** during FastAPI `lifespan` startup and guards forward passes with a `threading.Lock`. `BertExplainabilityService` reuses the same cached model and tokenizer.
- **Frontend (`app/frontend/`)**: React 18 + Vite + TypeScript + Tailwind CSS v4 + Recharts + Lucide React (`React.lazy` route splitting):
  - **Dashboard (`/`)**: Live `/health` & `/model-info` status, validation metric cards, Config A/B/C chart, and live browser session activity.
  - **Single Review Analyzer (`/analyze`)**: Calibrated vs. Baseline comparison, probability bar charts, and on-demand **Explain Prediction** token highlighting + ranked attribution chart.
  - **Batch Analyzer (`/batch`)**: Up to `64` reviews per request with doughnut distribution chart and results table.
  - **Calibration Insights (`/calibration`)**: Phase 8 ECE, Brier, NLL, and high-confidence error charts.
  - **Prediction History (`/history`)**: Temporary browser `sessionStorage` log.
  - **About Model (`/about`)**: Architecture, dataset, and inference pipeline summary.

---

## Technology Stack

| Layer | Technologies |
| --- | --- |
| ML / NLP | Python `3.11`, PyTorch `2.16`, Hugging Face Transformers `4.57.6`, Scikit-learn, Pandas, NumPy |
| Backend | FastAPI, Pydantic v2, Uvicorn, Pytest, HTTPX |
| Frontend | React `18`, TypeScript `5.6`, Vite `6`, Tailwind CSS `4`, React Router, Axios, Recharts, Lucide React |
| Hardware | Apple Silicon MPS (with CPU fallback) |

---

## Installation & Running Instructions (macOS / Apple Silicon)

### Prerequisites
- Python `3.11`, Node.js (`v25.4.0` tested) & npm (`11.7.0` tested)
- Fine-tuned checkpoint at `models/bert/best_checkpoint/` (`7` files) and Phase 8 calibration artifacts under `experiments/bert/phase8_calibration/` (excluded from Git; see [reports/PROJECT_HANDOFF.md](reports/PROJECT_HANDOFF.md)).

### 1. Python Environment & Backend
```bash
cd bert-text-classification
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Start FastAPI (single worker for MPS safety)
.venv/bin/uvicorn app.backend.main:app --host 127.0.0.1 --port 8000 --workers 1
```
*(If port `8000` is occupied, start Uvicorn on e.g. `--port 8010` and pass `VITE_BACKEND_URL=http://127.0.0.1:8010` to Vite.)*

### 2. React Frontend
```bash
cd bert-text-classification/app/frontend
cp .env.example .env
npm install
npm run dev
```
Open `http://127.0.0.1:5173/`.

### 3. Verify API Health
```bash
curl -s http://127.0.0.1:8000/api/v1/health
```

---

## API Endpoints (`/api/v1`)

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/v1/health` | Service readiness, `model_loaded`, `calibration_loaded`, `device` |
| `GET` | `/api/v1/model-info` | Architecture metadata, `default_temperature`, `default_threshold`, validation summary |
| `POST` | `/api/v1/predict` | Single-review prediction (`use_calibration=true` default, optional `temperature`/`threshold` overrides) |
| `POST` | `/api/v1/predict/batch` | Batch prediction (up to `64` reviews, `10,000` chars max each) |
| `POST` | `/api/v1/explain` | Token-level Integrated Gradients (`n_steps=16`) or `gradient_x_input` attribution |

Full schemas and `curl` examples: [app/backend/README.md](app/backend/README.md).

---

## Testing

```bash
# Full Python + FastAPI regression suite (177 tests)
cd bert-text-classification
.venv/bin/python -m pytest tests/ app/backend/tests/ -q

# Frontend TypeScript check & production build
cd app/frontend
npm run typecheck
npm run build
```

---

## Project Folder Structure

```text
bert-text-classification/
├── app/
│   ├── backend/          # FastAPI app, schemas, cached BERT + explainability services, API tests
│   └── frontend/         # React + Vite + TypeScript + Tailwind + Recharts dashboard
├── data/                 # Raw & processed IMDb splits (gitignored)
├── experiments/          # Configs, traditional ML & BERT runs, Phase 8 calibration JSONs/CSVs
├── models/               # Trained traditional ML & BERT checkpoint (gitignored)
├── notebooks/            # Phase 2 EDA notebook
├── reports/              # Phase 1–9 technical reports, handoff guide, and PNG figures
├── src/                  # Reusable preprocessing, BERT config/training/predictor, calibration modules
├── tests/                # Core ML, preprocessing, and calibration unit tests
├── .env.example          # Safe environment variable template
├── .gitignore            # Excludes .venv, node_modules, dist, data, checkpoints, secrets
└── requirements.txt      # Pinned Python dependencies
```

---

## Screenshots

*(UI screenshots can be added under `reports/figures/phase9/` after capturing from a live browser session.)*

- `Dashboard` — *Placeholder: System status, validation metrics, and session activity*
- `Single Review Analyzer` — *Placeholder: Calibrated vs. Baseline comparison + Integrated Gradients token highlights*
- `Batch & Calibration Insights` — *Placeholder: Doughnut distribution chart and Phase 8 calibration charts*

---

## Known Limitations & Future Improvements

- **Validation-Only Calibration & Threshold**: `T = 2.193095` and `threshold = 0.43` were selected on the `4,956`-sample validation split; independent evaluation on the held-out official IMDb test set remains future work.
- **Session-Only History**: Browser history uses `sessionStorage` and is not persisted to a backend database.
- **Single-Worker MPS Serving**: Uvicorn runs with `--workers 1` on Apple Silicon MPS; standard Linux CPU containers would require CPU-only PyTorch wheels and separate container testing.
- **Interactive Browser Automation**: Chrome DevTools DOM automation was unavailable on this host without remote debugging enabled (`DevToolsActivePort`).

---

## Key Documentation

- [Project Handoff Guide](reports/PROJECT_HANDOFF.md)
- [Phase 9 Final Completion Report](reports/phase9_final_project_completion_report.md)
- [Phase 8 Calibration & Inference Report](reports/phase8_calibration_and_inference_report.md)
- [Backend README](app/backend/README.md) · [Frontend README](app/frontend/README.md)
