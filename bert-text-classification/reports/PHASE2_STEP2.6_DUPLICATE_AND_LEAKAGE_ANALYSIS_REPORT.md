# Phase 2 – Step 2.6: Duplicate Review and Train-Test Data Leakage Analysis Report

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Status:** Completed (All 92 cells executed cleanly; 3 new charts / 20 total inline PNGs; 0 errors)

## 1. Files Modified / Created

| Action | Path | Purpose |
| --- | --- | --- |
| Modified | `notebooks/01_data_exploration.ipynb` | Appended Step 2.6 sections & 3 charts (92 cells total; Steps 2.1–2.5 preserved) |
| Created | `reports/PHASE2_STEP2.6_DUPLICATE_AND_LEAKAGE_ANALYSIS_REPORT.md` | This report |

No records were deleted or modified, and no Phase 1 files were changed.

## 2. Within-Dataset Exact Duplicate Findings

| Metric | `train_df` | `test_df` |
| --- | ---: | ---: |
| Total Records | `25,000` | `25,000` |
| Unique Review Texts | `24,904` | `24,801` |
| Extra Duplicate Records | **`96`** | **`199`** |
| Texts Appearing > 1 Time | `92` | `191` |
| Maximum Repetition Count | `3` | `5` |
| Repetition Distribution | `{2: 88, 3: 4}` | `{2: 186, 3: 3, 4: 1, 5: 1}` |
| Within-Split Label Conflicts | **`0`** | **`0`** |

### Breakdown by Sentiment

| Split | Sentiment | Total | Unique | Extra Duplicates | Duplicate Groups | Max Rep |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Train | Negative (`0`) | 12,500 | 12,432 | **68** | 64 | 3 |
| Train | Positive (`1`) | 12,500 | 12,472 | **28** | 28 | 2 |
| Test | Negative (`0`) | 12,500 | 12,361 | **139** | 137 | 3 |
| Test | Positive (`1`) | 12,500 | 12,440 | **60** | 54 | 5 |

Duplicates are notably more frequent in **negative** reviews than in positive reviews in both splits (`68` vs. `28` in train; `139` vs. `60` in test).

## 3. Cross-Dataset (Train ↔ Test) Overlap & Sentiment Agreement

| Metric | Value |
| --- | ---: |
| Unique Overlapping Review Texts | **`123`** |
| Training Records Involved | `123` (`0.49%` of train) |
| Test Records Involved | `123` (`0.49%` of test) |
| Both Negative (`0`) | `95` |
| Both Positive (`1`) | `28` |
| Cross-Split Label Conflicts | **`0`** |
| Global 50k Label Conflicts | **`0`** |

### Exact Accounting Reconciliation (Matches Phase 1 & Step 2.1)

- Combined 50,000 rows: **`49,582`** unique exact reviews, **`418`** extra duplicate records.
- `96 (within train) + 199 (within test) + 123 (train–test overlap) = 418` (**exact match**).

## 4. Data Leakage Implications

- Exact train–test overlap affects `123` test rows (`0.49%` of the test set), disproportionately concentrated in negative reviews (`95` vs. `28`).
- Although small in percentage terms, memorized examples can slightly inflate test accuracy.
- **Recommended evaluation strategy (for later phases):**
  1. Deduplicate within `train_df` *before* creating train/validation splits to prevent train↔val leakage.
  2. Report both the **standard official IMDb test score** (`25,000` rows) and an **overlap-free deduplicated test score** to confirm genuine generalization.

## 5. Visualizations Created

1. **Chart 1:** Extra duplicate records in Train (`96`) vs. Test (`199`).
2. **Chart 2:** Extra duplicate records grouped by sentiment (`68` vs. `28` in train; `139` vs. `60` in test).
3. **Chart 3:** Train-only (`24,781`), Test-only (`24,678`), and Overlapping (`123`) unique exact reviews.

## 6. Notebook Execution Status & Integrity

- **Executed via:** `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=180 notebooks/01_data_exploration.ipynb`
- **Total cells:** `92`
- **Step 2.6 inline PNG charts:** **`3`** (`20` total inline PNG visuals across notebook)
- **Total errors:** **`0`**
- **Notebook size:** `1,482,643` bytes
- **Original DataFrames:** Verified via assertion that `train_df` and `test_df` remain unchanged at `(25,000, 3)`.

## 7. Warnings or Discrepancies

- **None.** All duplicate and overlap counts match Phase 1 Step 1.4 and Phase 2 Step 2.1 exactly.
