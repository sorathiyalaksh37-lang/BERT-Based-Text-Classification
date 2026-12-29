# BERT-Based Intelligent Text Classification System

An end-to-end, calibrated NLP sentiment analysis system benchmarking classical machine learning baselines against a **fully fine-tuned 109-million-parameter `bert-base-uncased` transformer (`109,483,778` trainable parameters, 100% fine-tuned)** on the Stanford IMDb Large Movie Review Dataset — served via a cached FastAPI backend with Integrated Gradients explainability and a React + TypeScript analytics dashboard.

> All project source code, backend, frontend, tests, and reports live inside [`bert-text-classification/`](bert-text-classification/).

---

## Highlights

- **Full-Model Fine-Tuning (~109M Parameters)**: Fine-tuned **all `109,483,778` parameters** of `bert-base-uncased` (`109,482,240` encoder + pooler parameters + `1,538` binary classification head parameters) for `3` epochs (`AdamW`, `lr = 2e-5`, `max_length = 256`, effective batch size `16`, `float32`).
- **Leakage-Safe Data Pipeline**: Deduplicated IMDb training data and excluded `123` exact train–test overlaps (`19,823` train / `4,956` stratified validation; official `25,000` test set kept untouched).
- **Post-Hoc Probability Calibration**: Learned scalar Temperature Scaling (**`T = 2.1930951897198234`**) reduced 15-bin ECE from `0.075429` → **`0.052465`**, Log Loss from `0.376055` → **`0.245389`**, and high-confidence errors (`conf >= 0.95`) from `314` → **`14`** (`0` at `>= 0.99`).
- **Threshold Optimization**: Tuned decision threshold to **`0.43`**, improving validation F1-score from `0.915423` → **`0.917195`** (`Accuracy = 0.915658`).
- **Prediction Explainability**: Pure PyTorch **Integrated Gradients** (`n_steps=16`) + Gradient × Input over BERT `inputs_embeds` with WordPiece subword merging and special-token filtering.
- **Full-Stack Web Application**: Cached FastAPI backend (`--workers 1` for Apple Silicon MPS) + React 18 / Vite / TypeScript / Tailwind CSS / Recharts dashboard.

---

## Validation Results (`4,956` Validation Samples)

| Configuration | Accuracy | Precision | Recall | F1-Score | ROC-AUC | ECE (15 bins) | Brier Score | Log Loss / NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Config A — Original BERT (`T=1.0, thr=0.50`)** | `0.914245` | `0.906940` | `0.924066` | `0.915423` | `0.971531` | `0.075429` | `0.079007` | `0.376055` |
| **Config B — Temp-Scaled (`T=2.1931, thr=0.50`)** | `0.914245` | `0.906940` | `0.924066` | `0.915423` | `0.971531` | `0.052465` | `0.069166` | `0.245389` |
| **Config C — Temp-Scaled + Opt Thr (`T=2.1931, thr=0.43`)** | `0.915658` | `0.904650` | `0.930092` | `0.917195` | `0.971531` | `0.052465` | `0.069166` | `0.245389` |

*(Metrics are measured on the `4,956`-sample IMDb validation split; the official test set remains untouched.)*

---

## Tech Stack

- **ML & NLP**: Python `3.11`, PyTorch `2.16`, Hugging Face Transformers `4.57.6`, Scikit-learn, Pandas, NumPy
- **Backend**: FastAPI, Pydantic v2, Uvicorn, Pytest (`177` passing tests)
- **Frontend**: React `18`, TypeScript `5.6`, Vite `6`, Tailwind CSS `4`, Recharts, Lucide React

---

## Quick Start

```bash
# 1. Start FastAPI backend (from bert-text-classification/)
cd bert-text-classification
.venv/bin/uvicorn app.backend.main:app --host 127.0.0.1 --port 8000 --workers 1

# 2. Start React frontend (in another terminal)
cd bert-text-classification/app/frontend
npm install
npm run dev
```

For full setup, API schemas, and troubleshooting, see:
- [`bert-text-classification/README.md`](bert-text-classification/README.md)
- [`bert-text-classification/reports/PROJECT_HANDOFF.md`](bert-text-classification/reports/PROJECT_HANDOFF.md)
- [`bert-text-classification/reports/phase9_final_project_completion_report.md`](bert-text-classification/reports/phase9_final_project_completion_report.md)
