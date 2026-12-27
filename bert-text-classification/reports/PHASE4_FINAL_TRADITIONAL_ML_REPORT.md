# Phase 4 – Final Traditional Machine Learning Report

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Status:** **COMPLETE – Ready for Phase 5 (BERT Fine-Tuning)** (`76/76` unit tests passed; `0` warnings)

> **Important Scope Notice:** All performance metrics reported below are **validation results only** (`data/processed/phase4/validation.parquet`, `n = 4,956`). Neither `test_official_cleaned.parquet` nor `test_overlap_free_cleaned.parquet` was accessed or evaluated during Phase 4. Both test sets remain reserved for final evaluation.

Individual Phase 4 step reports:
- [PHASE4_STEP4.1_EXPERIMENT_SETUP_REPORT.md](PHASE4_STEP4.1_EXPERIMENT_SETUP_REPORT.md)
- [PHASE4_STEP4.2_TFIDF_LOGISTIC_REGRESSION_REPORT.md](PHASE4_STEP4.2_TFIDF_LOGISTIC_REGRESSION_REPORT.md)
- [PHASE4_STEP4.3_TFIDF_NAIVE_BAYES_REPORT.md](PHASE4_STEP4.3_TFIDF_NAIVE_BAYES_REPORT.md)
- [PHASE4_STEP4.4_TFIDF_LINEAR_SVM_REPORT.md](PHASE4_STEP4.4_TFIDF_LINEAR_SVM_REPORT.md)
- [PHASE4_STEP4.5_MODEL_COMPARISON_ERROR_ANALYSIS_REPORT.md](PHASE4_STEP4.5_MODEL_COMPARISON_ERROR_ANALYSIS_REPORT.md)

---

## 1. Phase Objective

Build, evaluate, compare, audit, and finalize three traditional NLP baseline models on a reproducible, leakage-safe split:
1. **TF-IDF + Logistic Regression**
2. **TF-IDF + Multinomial Naive Bayes**
3. **TF-IDF + Linear SVM (`LinearSVC`)**

## 2. Dataset & Split Methodology

- Source: `data/processed/step3_3/train_leakage_safe_cleaned.parquet` (`24,781` rows).
- Post-cleaning exact collision deduplication removed **`2`** same-sentiment duplicate rows (`24,781 → 24,779`; `0` label conflicts).
- Stratified 80/20 split (`random_state=42`):
  - **Train (`train.parquet`):** `19,823` rows (`9,954` pos / `50.21%`, `9,869` neg / `49.79%`)
  - **Validation (`validation.parquet`):** `4,956` rows (`2,489` pos / `50.22%`, `2,467` neg / `49.78%`)

## 3. Duplicate & Leakage Prevention

- Exact overlap verified **`0`** across all five pairs: `train ↔ validation`, `train ↔ test_official`, `train ↔ test_overlap_free`, `validation ↔ test_official`, and `validation ↔ test_overlap_free`.
- Every model fitted a fresh `TfidfVectorizer` strictly on training text only.

## 4. Shared TF-IDF Configuration (`experiments/configs/default.yaml`)

- `ngram_range`: `(1, 2)`
- `max_features`: `20,000`
- `min_df`: `2`
- `max_df`: `0.95`
- `sublinear_tf`: `True`
- `lowercase`: `True`
- **Fitted Feature Count (all 3 models):** **`20,000`**

## 5. Model Descriptions

1. **Logistic Regression:** Linear discriminative classifier (`solver="liblinear"`, `max_iter=1000`, `class_weight=None`, `random_state=42`). Outputs calibrated-style positive-class probabilities via `predict_proba()`.
2. **Multinomial Naive Bayes:** Generative probabilistic classifier (`alpha=1.0`, `fit_prior=True`, `force_alpha=True`) assuming conditional independence among TF-IDF features. Outputs probabilities via `predict_proba()`.
3. **Linear SVM (`LinearSVC`):** Maximum-margin linear classifier (`C=1.0`, `max_iter=5000`, `class_weight=None`, `random_state=42`). Does **not** expose `predict_proba()`; uses signed `decision_function()` margins for ROC-AUC.

## 6 & 7. Unified Validation Comparison Table (`n = 4,956`)

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | FP | FN | Total Errors | Train (s) | Val Latency (ms/rev) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression** | **`0.8923`** | `0.8853` | **`0.9024`** | **`0.8938`** | `0.9580` | `291` | `243` | **`534`** | `4.5825` | `0.1109` |
| **Linear SVM** | `0.8906` | **`0.8868`** | `0.8967` | `0.8917` | **`0.9581`** | `285` | `257` | `542` | **`4.5448`** | **`0.1087`** |
| **Multinomial NB** | `0.8692` | `0.8686` | `0.8714` | `0.8700` | `0.9419` | `328` | `320` | `648` | `4.5797` | `0.1104` |

*(Small latency differences between individual Step 4.2–4.4 runs and the Step 4.5 combined run reflect normal CPU timing variance.)*

## 8. Confusion Matrix Comparison (`[[TN, FP], [FN, TP]]`)

- **Logistic Regression:** `[[2176, 291], [243, 2246]]`
- **Linear SVM:** `[[2182, 285], [257, 2232]]`
- **Multinomial Naive Bayes:** `[[2139, 328], [320, 2169]]`

## 9. Error Analysis Findings (`validation_error_analysis.parquet`)

- **All 3 correct:** `4,101` (`82.75%`)
- **Single-model errors:** `331` (`6.68%`)
- **Two-model errors:** `179` (`3.61%`)
- **All 3 wrong:** `345` (`6.96%`)
- Qualitative patterns among shared errors include negation/contrast (*"cuts nothing, but there are no wasted moments"*), mixed opinions with positive opening words, very short implicit reviews, and potential label/sarcasm noise.
- High-confidence incorrect predictions: LR `12` (`P ≥ 0.90` or `≤ 0.10`), NB `13`, SVM `34` (`|margin| ≥ 1.0`). Score scales are not directly comparable across model families.

## 10. McNemar Statistical Comparison (Holm-Bonferroni Corrected)

- **$H_0$:** The two models have equal error rates on the validation set.

| Pair (A vs. B) | `b` (A right, B wrong) | `c` (A wrong, B right) | $\chi^2$ | Raw p-value | Holm p-value | Significant ($\alpha=0.05$)? |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **LR vs. NB** | `231` | `117` | `36.6925` | `1.3831e-09` | **`4.1493e-09`** | **Yes** |
| **LR vs. SVM** | `109` | `101` | `0.2333` | `0.6291` | **`0.6291`** | **No** |
| **NB vs. SVM** | `178` | `284` | `23.8636` | `1.0341e-06` | **`2.0681e-06`** | **Yes** |

Both Logistic Regression and Linear SVM show statistically significant improvements over Multinomial Naive Bayes. For **LR vs. SVM**, the non-significant result (`p_holm = 0.6291`) does **not** prove statistical equivalence — rather, the test did **not** find sufficient evidence of a difference in paired error rates on this validation split.

## 11. Training & Inference Efficiency

All three baselines train in **~4.5–4.6 seconds** (including TF-IDF vectorization over `19,823` reviews) and score the `4,956`-review validation set in **~0.54–0.55 seconds** (~`0.11 ms/review`) on CPU.

## 12. Audited Model Artifact Locations (Gitignored)

| Model | Artifact Path | Size | Features | Score Type |
| --- | --- | ---: | ---: | --- |
| Logistic Regression | `models/traditional/logistic_regression_tfidf.joblib` | `0.88 MB` | `20,000` | `probability` |
| Multinomial NB | `models/traditional/naive_bayes_tfidf.joblib` | `1.34 MB` | `20,000` | `probability` |
| Linear SVM | `models/traditional/linear_svm_tfidf.joblib` | `0.88 MB` | `20,000` | `decision_function` |

Metadata JSONs match `traditional_ml_comparison.csv` and `traditional_ml_comparison.json` across all metrics, split sizes, feature counts, and seeds (`42`).

## 13. Reusable Prediction Interface (`src/models/traditional/predictor.py`)

- `list_supported_models()` → `["logistic_regression", "naive_bayes", "linear_svm"]`
- `predict_sentiment(model_name, texts, artifact_path=None)` — accepts a single string or sequence of strings, validates inputs safely, loads the persisted artifact without retraining/refitting, and returns explicit dicts: `{"model", "label", "sentiment", "score_type", "score"}`.

## 14. Recommended Baseline Candidate

**Recommended Baseline Candidate: TF-IDF + Logistic Regression**
- Highest validation **Accuracy (`0.8923`)**, **Recall (`0.9024`)**, and **F1-score (`0.8938`)**.
- Fewest total validation errors (**`534`** vs. `542` for SVM and `648` for NB).
- Tied-top **ROC-AUC (`0.9580`)** and produces native probability outputs useful for thresholding and downstream API confidence display.
- **Strong Alternative:** **Linear SVM** achieves marginally higher Precision (`0.8868`), ROC-AUC (`0.9581`), and slightly faster latency (`0.1087 ms/review`), with no statistically significant evidence of a paired error-rate difference vs. LR (`p_holm = 0.6291`).

## 15. Limitations

- Bag-of-n-grams TF-IDF cannot model long-range context, complex negation scope, or sarcasm.
- No hyperparameter tuning was performed (baseline configurations only).
- All results are **validation-only**; official and overlap-free test sets remain untouched.
- Exact duplicate checks did not cover fuzzy/semantic near-duplicates.

## 16. Phase 4 Completion Checklist

- [x] All 6 Phase 4 step reports exist (`4.1` through `4.6`).
- [x] All 3 model artifacts load cleanly and predict valid finite outputs on sample reviews.
- [x] Metadata JSONs and comparison CSV/JSON agree on all metrics, configs, seeds, and split sizes.
- [x] Reusable prediction interface implemented and tested (`src/models/traditional/predictor.py`).
- [x] `python -m pytest -v` passes: **`76 passed in 4.41s`** (`0` failed, `0` warnings).
- [x] Official and supplemental test datasets were **never** accessed or evaluated.
- [x] Original Phase 3 and Phase 4 split datasets remain unchanged.
- [x] Phase 5 (BERT) has **not** been started.
