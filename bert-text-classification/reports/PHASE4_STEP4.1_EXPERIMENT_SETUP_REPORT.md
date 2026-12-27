# Phase 4 – Step 4.1: Traditional ML Experiment Setup Report

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Status:** **COMPLETE** (`54/54` unit tests passed; zero leakage verified; no models trained yet)

## 1. Objective

Prepare a reproducible, leakage-safe 80/20 stratified train-validation split and reusable binary classification evaluation utilities for comparing three traditional ML baselines: Logistic Regression, Multinomial Naive Bayes, and Linear SVM.

## 2. Dataset Sources & Files Created / Modified

- **Source datasets (read-only, untouched):**
  - `data/processed/step3_3/train_leakage_safe_cleaned.parquet` (`24,781` rows)
  - `data/processed/step3_3/test_official_cleaned.parquet` (`25,000` rows)
  - `data/processed/step3_3/test_overlap_free_cleaned.parquet` (`24,877` rows)
- **Created:**
  - `src/evaluation/__init__.py` & `src/evaluation/classification_metrics.py`
  - `src/preprocessing/split_utils.py`
  - `data/processed/phase4/train.parquet` (`16.43 MB`)
  - `data/processed/phase4/validation.parquet` (`4.12 MB`)
  - `tests/test_classification_metrics.py` (`5` tests)
  - `tests/test_train_val_split.py` (`4` tests)
  - `reports/PHASE4_STEP4.1_EXPERIMENT_SETUP_REPORT.md` (this report)
- **Modified:**
  - `src/config/settings.py` (added Phase 4 split paths, TF-IDF defaults, metric list)
  - `experiments/configs/default.yaml` (added `traditional_ml` section)
  - `src/preprocessing/__init__.py` (exported `prepare_experiment_split`)

## 3. Post-Cleaning Duplicate Investigation

- Exact duplicate rows found in `train_leakage_safe_cleaned.parquet`: **`4` rows (`2` same-sentiment pairs)**
  - `train/pos/1327_9.txt` & `train/pos/1330_9.txt` (both `1`)
  - `train/neg/8537_4.txt` & `train/neg/8538_4.txt` (both `0`)
- Conflicting-label duplicates: **`0`**
- Rows removed before splitting (keeping first occurrence): **`2`** (`24,781 → 24,779`)
- **Why necessary:** Prevents either pair from splitting across `train` and `validation`, which would introduce train↔validation leakage. Step 3.3 datasets remain untouched.

## 4. Train-Validation Split Sizes & Class Distributions

Created via `sklearn.model_selection.train_test_split(..., test_size=0.20, stratify=y, random_state=42)`:

| Split | File | Rows | Positive (`1`) | Negative (`0`) |
| --- | --- | ---: | ---: | ---: |
| **Train (80%)** | `data/processed/phase4/train.parquet` | **`19,823`** | `9,954` (`50.21%`) | `9,869` (`49.79%`) |
| **Validation (20%)** | `data/processed/phase4/validation.parquet` | **`4,956`** | `2,489` (`50.22%`) | `2,467` (`49.78%`) |

*(Total: `19,823 + 4,956 = 24,779` unique cleaned training reviews.)*

## 5. Leakage & Reproducibility Verification

| Pair Checked | Exact Text Overlap | Status |
| --- | ---: | --- |
| `train` ↔ `validation` | **`0`** | **PASS** |
| `train` ↔ `test_official` | **`0`** | **PASS** |
| `train` ↔ `test_overlap_free` | **`0`** | **PASS** |
| `validation` ↔ `test_official` | **`0`** | **PASS** |
| `validation` ↔ `test_overlap_free` | **`0`** | **PASS** |

- Repeated calls to `prepare_experiment_split(..., random_state=42)` produced byte-identical DataFrames (`pd.testing.assert_frame_equal` passed).
- Original Step 3.3 `train_leakage_safe_cleaned`, `test_official_cleaned`, and `test_overlap_free_cleaned` DataFrames remained unchanged.

## 6. Evaluation Utilities (`src/evaluation/classification_metrics.py`)

- `compute_binary_metrics(y_true, y_pred, y_score=None, pos_label=1)` — returns `accuracy`, `precision`, `recall`, `f1`, `roc_auc` (optional), `confusion_matrix` (`[[TN, FP], [FN, TP]]`), and `classification_report` dict. Rejects empty, mismatched, NaN/inf, or non-binary inputs with `ValueError`.
- `evaluate_predictions(model, X, y_true, pos_label=1)` — automatically uses `predict_proba` when available (e.g., Logistic Regression, Naive Bayes) and falls back to `decision_function` for models without `predict_proba` (e.g., Linear SVM).

## 7. Configuration Changes

Added `traditional_ml` section to `experiments/configs/default.yaml` and matching constants in `src/config/settings.py`:
- `split_ratio_train: 0.80`, `split_ratio_val: 0.20`, `random_seed: 42`
- `train_split_path`, `val_split_path` (`data/processed/phase4/`)
- Initial configurable TF-IDF values (to be finalized in Step 4.2): `tfidf_max_features: 20000`, `tfidf_ngram_range: [1, 2]`
- `evaluation_metrics: [accuracy, precision, recall, f1, roc_auc]`

## 8. Unit-Test Results

- **Command:** `python -m pytest -v`
- **Result:** **`54 passed in 3.75s`** (`0` failed, `0` warnings)
  - `test_text_cleaner.py`: `27`
  - `test_dataset_deduplicator.py`: `9`
  - `test_dataset_loader.py`: `9`
  - `test_classification_metrics.py`: `5`
  - `test_train_val_split.py`: `4`

## 9. Known Limitations & Next Step

- Only exact post-cleaning duplicates were removed prior to splitting (no fuzzy/near-duplicate removal).
- Official and supplemental test sets were **not** used for splitting, tuning, or evaluation.
- No TF-IDF features or ML models have been built or trained yet. Stopped before **Step 4.2**.
