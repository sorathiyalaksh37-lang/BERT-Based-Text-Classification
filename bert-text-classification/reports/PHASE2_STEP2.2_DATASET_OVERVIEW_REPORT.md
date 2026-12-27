# Phase 2 – Step 2.2: Dataset Overview and Statistical Analysis Report

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Status:** Completed (All 13 code cells executed end-to-end with zero errors)

## 1. Files Modified / Created

| Action | Path | Purpose |
| --- | --- | --- |
| Modified | `notebooks/01_data_exploration.ipynb` | Appended Step 2.2 sections (now 33 cells total; Step 2.1 preserved intact) |
| Created | `reports/PHASE2_STEP2.2_DATASET_OVERVIEW_REPORT.md` | This report |

No original IMDb files, Phase 1 files, or configuration files were modified.

## 2. Dataset Dimensions, Schema & Memory Usage

Both `train_df` and `test_df` share an identical schema:
- **Dimensions:** `25,000` rows × `3` columns each
- **Columns & Dtypes:** `review` (`object`), `sentiment` (`int64`), `file_path` (`object`)

| DataFrame | Shallow Memory (`info()`) | `review` (deep) | `sentiment` (deep) | `file_path` (deep) | Total Deep Memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| `train_df` | `586.1+ KB` | `37.82 MB` | `0.19 MB` | `2.25 MB` | **`40.26 MB`** |
| `test_df` | `586.1+ KB` | `36.85 MB` | `0.19 MB` | `2.22 MB` | **`39.26 MB`** |

### Missing & Unique Values

| Dataset | Column | Missing | Unique | Total Rows |
| --- | --- | ---: | ---: | ---: |
| `train_df` | `review` | `0` | `24,904` | `25,000` |
| `train_df` | `sentiment` | `0` | `2` | `25,000` |
| `train_df` | `file_path` | `0` | `25,000` | `25,000` |
| `test_df` | `review` | `0` | `24,801` | `25,000` |
| `test_df` | `sentiment` | `0` | `2` | `25,000` |
| `test_df` | `file_path` | `0` | `25,000` | `25,000` |

## 3. Review Length Statistics

Computed on temporary copies (`train_stats_df`, `test_stats_df`) using `str.len()` (`char_count`) and whitespace splitting `str.split()` (`word_count`).

### Character Count (`char_count`)

| Split | Mean | Median | Min | Max | Std | P25 | P50 | P75 | P90 | P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | `1,325.07` | `979.0` | `52` | `13,704` | `1,003.13` | `702.0` | `979.0` | `1,614.0` | `2,617.0` | `3,432.05` |
| Test | `1,293.79` | `962.0` | `32` | `12,988` | `975.91` | `696.0` | `962.0` | `1,572.0` | `2,544.1` | `3,333.00` |

### Word Count (`word_count`)

| Split | Mean | Median | Min | Max | Std | P25 | P50 | P75 | P90 | P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | `233.79` | `174.0` | `10` | `2,470` | `173.73` | `127.0` | `174.0` | `284.0` | `458.0` | `598.00` |
| Test | `228.53` | `172.0` | `4` | `2,278` | `168.88` | `126.0` | `172.0` | `277.0` | `444.0` | `582.05` |

## 4. Sentiment-wise Length Comparisons

### Word Count by Sentiment

| Group | Mean | Median | Min | Max | Std | P75 | P90 | P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train Positive (`1`) | `236.71` | `174.0` | `12` | `2,470` | `180.49` | `291.0` | `472.0` | `619.05` |
| Train Negative (`0`) | `230.87` | `174.0` | `10` | `1,522` | `166.66` | `278.0` | `441.0` | `575.00` |
| Test Positive (`1`) | `228.99` | `170.0` | `10` | `2,278` | `174.38` | `276.0` | `456.0` | `594.00` |
| Test Negative (`0`) | `228.06` | `173.5` | `4` | `1,090` | `163.21` | `278.0` | `432.0` | `566.00` |

### Character Count by Sentiment

| Group | Mean | Median | Min | Max | Std | P75 | P90 | P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train Positive (`1`) | `1,347.16` | `982.0` | `70` | `13,704` | `1,046.75` | `1,651.0` | `2,739.3` | `3,564.00` |
| Train Negative (`0`) | `1,302.98` | `976.5` | `52` | `8,969` | `957.07` | `1,568.0` | `2,510.0` | `3,282.00` |
| Test Positive (`1`) | `1,302.44` | `954.0` | `65` | `12,988` | `1,015.56` | `1,577.5` | `2,621.1` | `3,417.05` |
| Test Negative (`0`) | `1,285.15` | `970.0` | `32` | `6,385` | `934.54` | `1,566.0` | `2,460.2` | `3,244.05` |

## 5. Shortest and Longest Review Observations

- **Train shortest (5):** 4 negative (`10–12` words) and 1 positive (`12` words). Shortest: `10` words / `52` chars (`train/neg/10962_3.txt`).
- **Train longest (5):** All 5 are positive (`1,601–2,470` words). Longest: `2,470` words / `13,704` chars (`train/pos/1175_9.txt`).
- **Test shortest (5):** All 5 are negative (`4–9` words). Shortest by words: `4` words / `51` chars (`test/neg/5147_1.txt`: *"Primary plot!Primary direction!Poor interpretation."* — no spaces after `!`).
- **Test longest (5):** All 5 are positive (`1,366–2,278` words). Longest: `2,278` words / `12,988` chars (`test/pos/8647_10.txt`).
- **Key pattern:** Positive and negative median lengths are nearly identical (`174.0` vs. `174.0` in train; `170.0` vs. `173.5` in test), while the extreme upper tail consists predominantly of positive reviews.

## 6. Notebook Execution Status & Integrity

- **Executed via:** `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=120 notebooks/01_data_exploration.ipynb` (inside `.venv`, Python `3.11.15`).
- **Result:** **PASS** — All 13 code cells (`exec_count` 1–13) executed cleanly with zero errors.
- **Notebook size:** `51,344` bytes (all Step 2.1 and Step 2.2 outputs saved inline).
- **Original DataFrames:** Verified via assertion that `train_df` and `test_df` remain `(25000, 3)` with original columns `['review', 'sentiment', 'file_path']`.

## 7. Warnings or Discrepancies

- **No errors or discrepancies.**
- **Note on whitespace splitting:** Missing spaces after punctuation (e.g., `plot!Primary`) slightly reduce raw `str.split()` word counts on affected reviews.
- **BERT context note:** P90 (`444–458` words) and P95 (`582–598` words) exceed the initial `max_seq_length: 256` setting — to be evaluated further during BERT tokenization analysis.
