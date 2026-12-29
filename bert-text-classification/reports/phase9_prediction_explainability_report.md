# Phase 9 – Step 9.8: Prediction Explainability Report

**Project:** BERT-Based Intelligent Text Classification System  
**Phase:** Phase 9 – Step 9.8: Token-Level Prediction Explainability  
**Status:** Completed (`177` pytest tests passed; Frontend TypeScript & Build passed; Live MPS explainability verified)

---

## 1. Architecture Audit

Inspected `app/backend/services/sentiment_service.py`, `app/backend/api/routes.py`, `app/backend/schemas/sentiment.py`, `app/backend/config.py`, and `app/frontend/src/pages/SingleReviewPage.tsx`:
- `CachedBertSentimentService` caches the fine-tuned `BertForSequenceClassification` model, tokenizer, and Phase 8 calibration parameters (`T = 2.1930951897198234`, `threshold = 0.43`) once at FastAPI startup, guarding forward passes with `self._lock` on Apple Silicon `mps` / `cpu`.
- Environment check showed `captum` and `shap` are not installed in `.venv` (`torch==2.16.0`, `transformers==4.57.6`).

---

## 2. Explainability Method Comparison & Selection

| Method | Compatibility | MPS & Latency | Explanation Quality | Decision |
|---|---|---|---|---|
| **Integrated Gradients (pure PyTorch over `inputs_embeds`)** | Native `torch==2.16.0` + `BertForSequenceClassification` | Full MPS support (`~183–185 ms` warm at `16` steps) | Axiomatically sound path-integrated attributions; captures temperature scaling | **Selected (Primary)** |
| **Gradient × Input (`gradient_x_input`)** | Native `torch==2.16.0` | Fastest (`1` backward pass) | Noisier than IG; useful fast option | **Supported (Secondary)** |
| **Captum / SHAP** | Not installed in `.venv` | Extra dependency & SHAP perturbation cost (`50+` forward passes) | Good, but unnecessary dependency overhead | Rejected |
| **Raw Attention Weights** | Built-in | Fast | Unreliable as standalone explanation | Rejected |

**Justification**: Implementing Integrated Gradients directly in PyTorch (`torch.autograd.grad` over interpolated `inputs_embeds` toward `softmax(logits / T)[:, 1]`) requires zero new dependencies, works natively on Apple Silicon `mps`, reuses the exact cached model/tokenizer, and incorporates temperature scaling `T` consistently.

---

## 3. Files Created & Modified

- **Created**:
  - `app/backend/services/explainability_service.py` — `BertExplainabilityService` (Integrated Gradients + Gradient × Input, WordPiece `##` subword merging, `[CLS]`/`[SEP]`/`[PAD]` filtering, truncation detection).
  - `app/frontend/src/components/ExplanationPanel.tsx` — highlighted token chips (green positive, red negative, grey neutral), ranked Recharts attribution bar chart, top positive/negative word lists, and causal-reasoning disclaimer.
  - `reports/phase9_prediction_explainability_report.md` — this report.
- **Modified**:
  - `app/backend/schemas/sentiment.py` & `app/backend/schemas/__init__.py` — added `ExplainRequest`, `TokenAttribution`, `ExplainResponse`.
  - `app/backend/services/__init__.py` — exported `BertExplainabilityService`.
  - `app/backend/api/routes.py` — added `POST /api/v1/explain`.
  - `app/backend/tests/test_backend_api.py` — added `test_explain_endpoint_calibrated_baseline_and_validation`.
  - `app/frontend/src/types/sentiment.ts`, `app/frontend/src/services/api.ts`, `app/frontend/src/pages/SingleReviewPage.tsx` — added on-demand **"Explain Prediction"** button, loading/error states, and `ExplanationPanel`.

---

## 4. API Request & Response Example

**Request (`POST /api/v1/explain`)**:
```json
{
  "text": "I absolutely loved this movie. The acting was excellent and the story was wonderful.",
  "use_calibration": true,
  "method": "integrated_gradients",
  "n_steps": 16
}
```

**Live MPS Verification Results**:
- **Positive review** (`POSITIVE`, `positive_probability = 0.9526`, `T = 2.1931`, `threshold = 0.43`):
  - Top positive tokens: `wonderful (+0.1105)`, `loved (+0.0854)`, `i (+0.0355)`
- **Negative review** (`NEGATIVE`, `positive_probability = 0.0509`, `185.36 ms`):
  - Top negative tokens: `disappointing (-0.1815)`, `was (-0.0982)`, `boring (-0.0826)`
- **Ambiguous review** (`NEGATIVE`, `positive_probability = 0.1316`, `182.74 ms`):
  - Top positive: `moments (+0.0447)` | Top negative: `dragged (-0.1905)`, `pacing (-0.1645)`
- **Concurrent `/api/v1/predict` + `/api/v1/explain` (`4` workers, `6` requests)**: All `6` returned `200 OK`.

---

## 5. Testing & Build Results

- **Backend & Full Project Suite (`.venv/bin/python -m pytest tests/ app/backend/tests/ -q`)**: **`177 passed in 13.82s`** (`0` failed, `0` skipped).
- **Frontend (`npm run typecheck` & `npm run build`)**: `0` TypeScript errors; built in `1.24s` (`SingleReviewPage` chunk `14.57 kB`).

---

## 6. Known Limitations

- Attribution scores depend on the chosen baseline (zero embedding) and integration steps (`n_steps=16` by default); they reflect sensitivity of the model output to each token, **not** proof of causal reasoning.
- Reviews exceeding `256` WordPiece tokens are truncated (`truncated: true` is reported in the response).
- Interactive Chrome DevTools DOM testing remained unavailable because Chrome remote debugging (`DevToolsActivePort`) was not enabled on the host.
