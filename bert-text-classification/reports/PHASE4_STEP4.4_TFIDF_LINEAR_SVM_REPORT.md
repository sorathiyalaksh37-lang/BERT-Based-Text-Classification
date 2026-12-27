# Phase 4 – Step 4.4: TF-IDF + Linear SVM Report

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Status:** **COMPLETE** (`65/65` unit tests passed; 0 warnings; test datasets untouched)

## 1. Objective & Methodology

Train, evaluate, test, and persist the third traditional ML baseline (**TF-IDF + Linear SVM / `LinearSVC`**) on the exact same Phase 4 stratified 80/20 split and TF-IDF settings as Steps 4.2 and 4.3. A fresh `TfidfVectorizer` was fitted strictly on training data. Neither `test_official` nor `test_overlap_free` was accessed.

## 2. Dataset Sizes & Class Distributions

| Split | File | Rows | Positive (`1`) | Negative (`0`) |
| --- | --- | ---: | ---: | ---: |
| **Train (80%)** | `data/processed/phase4/train.parquet` | `19,823` | `9,954` (`50.21%`) | `9,869` (`49.79%`) |
| **Validation (20%)** | `data/processed/phase4/validation.parquet` | `4,956` | `2,489` (`50.22%`) | `2,467` (`49.78%`) |

## 3. Configuration (`experiments/configs/default.yaml`)

- **TF-IDF (reused, not duplicated):** `ngram_range=(1, 2)`, `max_features=20000`, `min_df=2`, `max_df=0.95`, `sublinear_tf=True`, `lowercase=True` → **`20,000` features**
- **Linear SVM (`LinearSVC`):** `C=1.0`, `class_weight=None`, `max_iter=5000`, `random_state=42`

## 4. Validation Metrics & ROC-AUC Methodology

`LinearSVC` does not expose `predict_proba()`. Continuous signed margins from `decision_function()` were passed to `evaluate_predictions()` and `roc_curve()` to compute ROC-AUC cleanly.

| Metric | Value |
| --- | ---: |
| **Accuracy** | **`0.8906`** |
| **Precision** | **`0.8868`** |
| **Recall** | **`0.8967`** |
| **F1-score** | **`0.8917`** |
| **ROC-AUC (decision scores)** | **`0.9581`** |
| **Training Time** | `4.5448 s` |
| **Validation Inference Time** | `0.5168 s` (`0.1043 ms / review`) |

## 5. Confusion Matrix Interpretation

```text
                  Predicted Neg (0)   Predicted Pos (1)
Actual Neg (0)          2,182               285
Actual Pos (1)            257             2,232
```

- **True Positive (TP = `2,232`):** Positive reviews correctly predicted as positive.
- **True Negative (TN = `2,182`):** Negative reviews correctly predicted as negative.
- **False Positive (FP = `285`):** Negative reviews mistakenly predicted as positive.
- **False Negative (FN = `257`):** Positive reviews mistakenly predicted as negative.

## 6. Saved Artifacts & Visualizations

- **Model + Vectorizer Bundle:** `models/traditional/linear_svm_tfidf.joblib` (gitignored)
- **Experiment Metadata JSON:** `experiments/traditional/linear_svm_metadata.json` (gitignored)
- **Figures (`reports/figures/phase4/step4_4/`):**
  - `01_confusion_matrix.png`
  - `02_roc_curve.png` (from `decision_function()` scores)
  - `03_top_tfidf_features.png` (signed Linear SVM coefficients: positive weights favor positive sentiment `1`, negative weights favor negative sentiment `0`)

## 7. Unit-Test Results

- **Command:** `python -m pytest -v`
- **Result:** **`65 passed in 4.71s`** (`3` new Linear SVM tests + `62` existing; `0` failures, `0` warnings).
- Running `python -W error::RuntimeWarning -m src.models.traditional.linear_svm` succeeded with zero warnings.

## 8. Limitations & Observations

- Linear SVM (`0.8906` accuracy, `0.8917` F1, `0.9581` ROC-AUC) performs very closely to Logistic Regression (`0.8923` / `0.8938` / `0.9580`) and notably outperforms Multinomial Naive Bayes (`0.8692` / `0.8700` / `0.9419`).
- `LinearSVC` outputs uncalibrated signed margins rather than calibrated probabilities; probability outputs would require calibration (e.g., `CalibratedClassifierCV`) if needed later.
- No hyperparameter tuning performed; test datasets remain untouched. Stopped before **Step 4.5**.
