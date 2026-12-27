# Phase 3 – Step 3.3: Dataset Text Cleaning Report

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Status:** Completed (`36/36` unit tests passed; all integrity & leakage checks passed)

## 1. Files Created / Modified

| Action | Path | Purpose |
| --- | --- | --- |
| Modified | `src/preprocessing/text_cleaner.py` | Added `clean_dataframe()` wrapper delegating strictly to `clean_text()` |
| Modified | `src/preprocessing/__init__.py` | Exported `clean_dataframe` |
| Modified | `tests/test_text_cleaner.py` | Added 2 unit tests for `clean_dataframe()` |
| Created | `data/processed/step3_3/train_deduplicated_cleaned.parquet` | Cleaned `train_deduplicated` (`19.90 MB`) |
| Created | `data/processed/step3_3/train_leakage_safe_cleaned.parquet` | Cleaned `train_leakage_safe` (`19.80 MB`) |
| Created | `data/processed/step3_3/test_official_cleaned.parquet` | Cleaned `test_official` (`19.47 MB`) |
| Created | `data/processed/step3_3/test_overlap_free_cleaned.parquet` | Cleaned `test_overlap_free` (`19.37 MB`) |
| Created | `reports/PHASE3_STEP3.3_DATASET_TEXT_CLEANING_REPORT.md` | This report |

No original IMDb files or Step 3.2 raw Parquet files were modified or overwritten.

## 2. Cleaning Statistics

Applied the exact `clean_text()` function from `src/preprocessing/text_cleaner.py` (no additional rules).

| Cleaned Dataset | Rows (`pos` / `neg`) | Changed Reviews | % Changed | Rem. HTML Tags | Rem. Edge / Multi WS | Empty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train_deduplicated_cleaned` | `24,904` (`12,472` / `12,432`) | `14,792` | `59.40%` | `0` | `0` / `0` | `0` |
| `train_leakage_safe_cleaned` | `24,781` (`12,444` / `12,337`) | `14,720` | `59.40%` | `0` | `0` / `0` | `0` |
| `test_official_cleaned` | `25,000` (`12,500` / `12,500`) | `14,718` | `58.87%` | `0` | `0` / `0` | `0` |
| `test_overlap_free_cleaned` | `24,877` (`12,472` / `12,405`) | `14,646` | `58.87%` | `0` | `0` / `0` | `0` |

- **Remaining HTML-entity regex matches (`2` per dataset):** False positives on literal non-entity text (`['&A;']` in `train/neg/4461_2.txt`, `['&H;']` in `train/pos/9634_8.txt`). Real HTML entities were decoded completely.

## 3. Before-and-After Examples

| File Path | Before | After |
| --- | --- | --- |
| `train/neg/10000_4.txt` | `...running out...<br /><br />Also known...` | `...running out... Also known...` |
| `train/neg/10001_4.txt` | `...just don't know.<br /><br />But could...` | `...just don't know. But could...` |
| `train/neg/10041_1.txt` | `...Tashan \x97 the mega-disappointing,` | `...Tashan - the mega-disappointing,` |

## 4. Post-Cleaning Duplicate Changes (Not Removed)

| Cleaned Dataset | Dups Before → After | New Dups | Label Conflicts |
| --- | ---: | ---: | ---: |
| `train_deduplicated_cleaned` | `0` → `2` | **`+2`** | `0` |
| `train_leakage_safe_cleaned` | `0` → `2` | **`+2`** | `0` |
| `test_official_cleaned` | `199` → `201` | **`+2`** | `0` |
| `test_overlap_free_cleaned` | `199` → `201` | **`+2`** | `0` |

In `train_leakage_safe_cleaned`, the 2 newly identical pairs (both same-sentiment, preserved as instructed) are:
- Positive (`1`, `1`): `train/pos/1327_9.txt` and `train/pos/1330_9.txt`
- Negative (`0`, `0`): `train/neg/8537_4.txt` and `train/neg/8538_4.txt`

## 5. Integrity, Idempotency & Post-Cleaning Leakage Checks

- Row counts, `sentiment` labels, `file_path` metadata, and row ordering are **identical** to Step 3.2 sources.
- `clean_text()` verified **idempotent** across every row of all 4 cleaned datasets.
- Cross-dataset determinism mismatches: **`0`** (same raw review always yields the exact same cleaned text).
- **Exact overlap checks on cleaned text:**
  - `train_leakage_safe_cleaned` ↔ `test_official_cleaned`: **`0`**
  - `train_leakage_safe_cleaned` ↔ `test_overlap_free_cleaned`: **`0`**
  - `train_deduplicated_cleaned` ↔ `test_official_cleaned`: **`123`** (unchanged from raw)

## 6. Unit-Test Results

- **Command:** `python -m pytest -v`
- **Result:** **`36 passed in 2.49s`** (`9` deduplicator tests + `27` text-cleaner tests; `0` failures, `0` warnings).

## 7. Known Limitations

- Two pairs per split became identical after cleaning formatting differences; they have `0` label conflicts and were intentionally preserved rather than silently dropped.
- No train/validation split, BERT tokenization, or model training has been performed yet.
