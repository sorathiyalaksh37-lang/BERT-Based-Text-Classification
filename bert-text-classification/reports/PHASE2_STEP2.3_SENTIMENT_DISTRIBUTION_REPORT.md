# Phase 2 – Step 2.3: Sentiment Distribution Analysis Report

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Status:** Completed (All 46 notebook cells verified; 5 inline charts rendered; 0 errors)

## 1. Files Modified / Created

| Action | Path | Purpose |
| --- | --- | --- |
| Modified | `notebooks/01_data_exploration.ipynb` | Appended Step 2.3 sections & 5 charts (46 cells total; Steps 2.1–2.2 preserved) |
| Created | `reports/PHASE2_STEP2.3_SENTIMENT_DISTRIBUTION_REPORT.md` | This report |

No Phase 1 files, configurations, or original IMDb dataset files were modified.

## 2. Sentiment Counts & Percentages

| Split | Negative (`0`) | Positive (`1`) | Total | Negative (%) | Positive (%) | Sum (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Train** | `12,500` | `12,500` | `25,000` | `50.00%` | `50.00%` | `100.00%` |
| **Test** | `12,500` | `12,500` | `25,000` | `50.00%` | `50.00%` | `100.00%` |

Both splits match the expected official IMDb counts exactly and sum to `100.00%`.

## 3. Charts Generated & Key Observations

All 5 charts were rendered inline using Matplotlib and Seaborn (`whitegrid` theme, consistent palette: Negative `#C44E52`, Positive `#4C72B0`):
1. **Chart 1:** Training dataset sentiment counts (`12,500` vs. `12,500`).
2. **Chart 2:** Test dataset sentiment counts (`12,500` vs. `12,500`).
3. **Chart 3:** Training dataset sentiment percentages (`50.0%` vs. `50.0%`).
4. **Chart 4:** Test dataset sentiment percentages (`50.0%` vs. `50.0%`).
5. **Chart 5:** Combined grouped comparison of Train vs. Test sentiment counts.

### Key Observations
- **Perfectly Balanced:** Equal class representation (`12,500` Positive / `12,500` Negative) in both splits eliminates majority-class bias.
- **No Label Shift:** Training and test sentiment distributions are identical in both count and proportion.
- **Evaluation Metrics:** While accuracy is meaningful on a balanced binary dataset, Precision, Recall, F1-score, ROC-AUC, and confusion matrices should still be reported to detect asymmetric errors (false positives vs. false negatives).

## 4. Notebook Execution Status & Integrity

- **Executed via:** `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=120 notebooks/01_data_exploration.ipynb` (inside `.venv`, Python `3.11.15`).
- **Total cells:** `46`
- **Rendered inline PNG charts:** **`5`**
- **Total errors:** **`0`**
- **Notebook size:** `212,301` bytes
- **DataFrame Integrity:** Verified via assertion that `train_df` and `test_df` remain unchanged at `(25,000, 3)` with columns `['review', 'sentiment', 'file_path']`.

## 5. Warnings or Discrepancies

- **None.** No errors, warnings, or count discrepancies occurred.
