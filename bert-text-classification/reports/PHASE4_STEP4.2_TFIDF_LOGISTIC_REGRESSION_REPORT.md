# Phase 4 – Step 4.2: TF-IDF + Logistic Regression Report

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Status:** **COMPLETE** (`58/58` unit tests passed; test datasets untouched)

## 1. Objective & Methodology

Build, train, evaluate, and persist the first traditional ML baseline (**TF-IDF + Logistic Regression**) using strictly the Phase 4 stratified 80/20 split (`train.parquet` / `validation.parquet`). `TfidfVectorizer` and `LogisticRegression` were fitted **only** on training data; validation text was transformed using the fitted vectorizer. Neither `test_official` nor `test_overlap_free` was accessed.

## 2. Dataset Sizes & Class Distributions

| Split | File | Rows | Positive (`1`) | Negative (`0`) |
| --- | --- | ---: | ---: | ---: |
| **Train (80%)** | `data/processed/phase4/train.parquet` | `19,823` | `9,954` (`50.21%`) | `9,869` (`49.79%`) |
| **Validation (20%)** | `data/processed/phase4/validation.parquet` | `4,956` | `2,489` (`50.22%`) | `2,467` (`49.78%`) |

## 3. Model & Vectorizer Configuration (`experiments/configs/default.yaml`)

- **TF-IDF (`TfidfVectorizer`):** `ngram_range=(1, 2)`, `max_features=20000`, `min_df=2`, `max_df=0.95`, `sublinear_tf=True`, `lowercase=True`
- **Fitted Feature Count:** **`20,000`**
- **Logistic Regression (`LogisticRegression`):** `max_iter=1000`, `random_state=42`, `solver="liblinear"`, `class_weight=None`

## 4. Validation Metrics (Positive Label = `1`)

| Metric | Value |
| --- | ---: |
| **Accuracy** | **`0.8923`** (`0.892252`) |
| **Precision** | **`0.8853`** (`0.885298`) |
| **Recall** | **`0.9024`** (`0.902370`) |
| **F1-score** | **`0.8938`** (`0.893752`) |
| **ROC-AUC** | **`0.9580`** (`0.958021`) |
| **Training Time** | `4.5825 s` |
| **Validation Inference Time** | `0.4827 s` (`0.0974 ms / review`) |

### Per-Class Classification Report

| Class | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| Negative (`0`) | `0.8995` | `0.8820` | `0.8907` | `2,467` |
| Positive (`1`) | `0.8853` | `0.9024` | `0.8938` | `2,489` |
| **Macro Avg** | `0.8924` | `0.8922` | `0.8922` | `4,956` |
| **Weighted Avg** | `0.8924` | `0.8923` | `0.8922` | `4,956` |

## 5. Confusion Matrix Interpretation

```text
                  Predicted Neg (0)   Predicted Pos (1)
Actual Neg (0)          2,176               291
Actual Pos (1)            243             2,246
```

- **True Positive (TP = `2,246`):** Positive reviews correctly predicted as positive.
- **True Negative (TN = `2,176`):** Negative reviews correctly predicted as negative.
- **False Positive (FP = `291`):** Negative reviews mistakenly predicted as positive.
- **False Negative (FN = `243`):** Positive reviews mistakenly predicted as negative.

## 6. Saved Artifacts & Visualizations

- **Model + Vectorizer Bundle:** `models/traditional/logistic_regression_tfidf.joblib` (gitignored)
- **Experiment Metadata JSON:** `experiments/traditional/logistic_regression_metadata.json` (gitignored; includes config, metrics, timing, and versions: Python `3.11.15`, `scikit-learn 1.9.1`, `numpy 1.26.4`, `pandas 2.3.3`, `joblib 1.6.0`)
- **Figures (`reports/figures/phase4/step4_2/`):**
  - `01_confusion_matrix.png`
  - `02_roc_curve.png`
  - `03_top_tfidf_features.png`

## 7. Unit-Test Results

- **Command:** `python -m pytest -v`
- **Result:** **`58 passed in 4.03s`** (`4` new Logistic Regression tests + `54` existing tests; `0` failures).
- **Verified:** TF-IDF fitted strictly on train (validation-only token excluded), valid prediction shapes/labels/probabilities `[0, 1]`, artifact save/load prediction parity, and empty/invalid input handling.

## 8. Warnings, Limitations & Observations

- **Minor warning:** Running `python -m src.models.traditional.logistic_regression` emitted a benign `runpy` `RuntimeWarning` because `src/models/traditional/__init__.py` eagerly imports the submodule. No impact on correctness or outputs.
- **Limitations:** No hyperparameter tuning performed yet; TF-IDF bag-of-n-grams cannot capture long-range context, sarcasm, or complex negation scope beyond bigrams. Test sets remain untouched. Stopped before **Step 4.3**.
