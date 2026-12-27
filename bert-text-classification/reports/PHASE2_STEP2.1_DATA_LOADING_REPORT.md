# Phase 2 – Step 2.1: IMDb Dataset Loading Report

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Status:** Completed (All notebook cells executed cleanly with zero errors)

## 1. Files Created / Modified

| Action | Path | Purpose |
| --- | --- | --- |
| Created | `notebooks/01_data_exploration.ipynb` | Executed EDA initialization notebook (17 cells: 11 Markdown sections, 6 code cells) |
| Created | `reports/PHASE2_STEP2.1_DATA_LOADING_REPORT.md` | This report |

No Phase 1 files, configurations, or original dataset files were modified.

## 2. Actual Dataset Paths Used

| Item | Actual Path | Status |
| --- | --- | --- |
| Archive | `data/aclImdb_v1.tar` | Exists (unmodified, not moved/renamed) |
| Extracted Root | `data/raw/aclImdb/` | Exists (used for loading) |
| Training Positive | `data/raw/aclImdb/train/pos/` | Loaded (`sentiment=1`) |
| Training Negative | `data/raw/aclImdb/train/neg/` | Loaded (`sentiment=0`) |
| Training Unsupervised | `data/raw/aclImdb/train/unsup/` | Excluded from supervised loading |
| Test Positive | `data/raw/aclImdb/test/pos/` | Loaded (`sentiment=1`) |
| Test Negative | `data/raw/aclImdb/test/neg/` | Loaded (`sentiment=0`) |

## 3. DataFrame Shapes, Schema & Counts

| DataFrame | Shape | Columns & Dtypes | Positive (`1`) | Negative (`0`) | Matches Expected? |
| --- | --- | --- | ---: | ---: | --- |
| `train_df` | `(25000, 3)` | `review` (`object`), `sentiment` (`int64`), `file_path` (`object`) | `12,500` | `12,500` | **Yes** |
| `test_df` | `(25000, 3)` | `review` (`object`), `sentiment` (`int64`), `file_path` (`object`) | `12,500` | `12,500` | **Yes** |

## 4. Data Quality & Duplicate Verification

| Split | Missing | Empty | Whitespace-Only | UTF-8 Decode Issues | Unique Reviews | Extra Duplicates (Preserved) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train_df` | `0` | `0` | `0` | `0` | `24,904` | `96` |
| `test_df` | `0` | `0` | `0` | `0` | `24,801` | `199` |
| **Combined (50k)** | **`0`** | **`0`** | **`0`** | **`0`** | **`49,582`** | **`418`** |

- **Cross-split exact overlap (`train` ↔ `test`):** `123` unique exact reviews (preserved, not removed).
- All counts match Phase 1 Step 1.4 verification exactly.

## 5. Notebook Execution Status

- **Executed via:** `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=120 notebooks/01_data_exploration.ipynb` (inside `.venv`, Python `3.11.15`).
- **Result:** **PASS** — All 6 code cells (`exec_count` 1–6) executed cleanly with zero errors or exceptions.
- **Notebook size after execution:** `27,693` bytes (outputs saved inline).
- **Random Seed / Device:** `SEED = 42`, active device `mps`.

## 6. Warnings or Discrepancies

- **No errors or count discrepancies.**
- **Note on archive naming:** Earlier setup docs mentioned `data/raw/aclImdb_v1.tar.gz`, while the actual user-provided archive is `data/aclImdb_v1.tar`. The extracted dataset at `data/raw/aclImdb/` was used directly without moving or renaming any files.
- **Raw HTML tags observed:** Sample negative review `data/raw/aclImdb/train/neg/9479_2.txt` contains `<br /><br />` tags, confirming original text was preserved verbatim.

## 7. Integrity Confirmation

Original IMDb dataset files under `data/aclImdb_v1.tar` and `data/raw/aclImdb/` remain **completely unchanged**. No duplicates were removed, no text was cleaned/preprocessed, no train/validation split was created, no tokenization occurred, and no models were trained.
