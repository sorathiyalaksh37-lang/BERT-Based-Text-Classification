# Phase 4 – Step 4.3: TF-IDF + Multinomial Naive Bayes Report

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Status:** **COMPLETE** (`62/62` unit tests passed; `RuntimeWarning` fixed; test datasets untouched)

## 1. Objective & Methodology

Train, evaluate, test, and persist the second traditional ML baseline (**TF-IDF + Multinomial Naive Bayes**) using the exact same Phase 4 stratified 80/20 split and TF-IDF configuration as Step 4.2 for a fair comparison. A fresh `TfidfVectorizer` was fitted strictly on training data. Neither `test_official` nor `test_overlap_free` was accessed.

## 2. Dataset Sizes & Class Distributions

| Split | File | Rows | Positive (`1`) | Negative (`0`) |
| --- | --- | ---: | ---: | ---: |
| **Train (80%)** | `data/processed/phase4/train.parquet` | `19,823` | `9,954` (`50.21%`) | `9,869` (`49.79%`) |
| **Validation (20%)** | `data/processed/phase4/validation.parquet` | `4,956` | `2,489` (`50.22%`) | `2,467` (`49.78%`) |

## 3. Configuration (`experiments/configs/default.yaml`)

- **TF-IDF (reused, not duplicated):** `ngram_range=(1, 2)`, `max_features=20000`, `min_df=2`, `max_df=0.95`, `sublinear_tf=True`, `lowercase=True` → **`20,000` features**
- **Multinomial Naive Bayes:** `alpha=1.0`, `fit_prior=True`, `force_alpha=True`

## 4. Validation Metrics (Positive Label = `1`)

| Metric | Value |
| --- | ---: |
| **Accuracy** | **`0.8692`** |
| **Precision** | **`0.8686`** |
| **Recall** | **`0.8714`** |
| **F1-score** | **`0.8700`** |
| **ROC-AUC** | **`0.9419`** |
| **Training Time** | `4.5797 s` |
| **Validation Inference Time** | `0.6170 s` (`0.1245 ms / review`) |

## 5. Confusion Matrix Interpretation

```text
                  Predicted Neg (0)   Predicted Pos (1)
Actual Neg (0)          2,139               328
Actual Pos (1)            320             2,169
```

- **True Positive (TP = `2,169`):** Positive reviews correctly predicted as positive.
- **True Negative (TN = `2,139`):** Negative reviews correctly predicted as negative.
- **False Positive (FP = `328`):** Negative reviews mistakenly predicted as positive.
- **False Negative (FN = `320`):** Positive reviews mistakenly predicted as negative.

## 6. Saved Artifacts & Visualizations

- **Model + Vectorizer Bundle:** `models/traditional/naive_bayes_tfidf.joblib` (gitignored)
- **Experiment Metadata JSON:** `experiments/traditional/naive_bayes_metadata.json` (gitignored)
- **Figures (`reports/figures/phase4/step4_3/`):**
  - `01_confusion_matrix.png`
  - `02_roc_curve.png`
  - `03_top_tfidf_features.png` (exact Naive Bayes log-odds: `log P(w|pos) - log P(w|neg)`)

## 7. `runpy` RuntimeWarning Fix

Converted `src/models/traditional/__init__.py` from eager submodule imports to PEP 562 lazy `__getattr__` exports. Verified zero warnings by executing `python -W error::RuntimeWarning -m src.models.traditional.naive_bayes` and via regression test `test_lazy_init_no_runpy_runtime_warning`.

## 8. Unit-Test Results

- **Command:** `python -m pytest -v`
- **Result:** **`62 passed in 4.09s`** (`4` new Naive Bayes & lazy-import tests + `58` existing; `0` failures).

## 9. Limitations & Observations

- Multinomial Naive Bayes assumes conditional independence among TF-IDF features, causing slightly lower accuracy (`0.8692`) and F1 (`0.8700`) than Logistic Regression (`0.8923` / `0.8938`) on the same split and features.
- No hyperparameter tuning was performed, and test sets remain untouched. Stopped before **Step 4.4**.
