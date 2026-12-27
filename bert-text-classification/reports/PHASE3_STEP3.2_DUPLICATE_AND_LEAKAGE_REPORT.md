# Phase 3 – Step 3.2: Duplicate Handling and Leakage-Aware Dataset Preparation Report

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Status:** Completed (`34/34` unit tests passed; all 8 data integrity checks passed)

## 1. Files Created / Modified

| Action | Path | Purpose |
| --- | --- | --- |
| Created | `src/preprocessing/dataset_deduplicator.py` | Reusable, deterministic exact duplicate & leakage-aware prep utilities |
| Modified | `src/preprocessing/__init__.py` | Exports deduplicator functions alongside text cleaner |
| Modified | `src/preprocessing/text_cleaner.py` | Fixed Step 3.1 minor inline closing tag spacing issue (`<a>film</a>.` → `film.`) |
| Created | `tests/test_dataset_deduplicator.py` | 9 unit tests for duplicate detection, leakage exclusion, conflicts, immutability |
| Modified | `tests/test_text_cleaner.py` | Updated tag test + added regression test for inline closing tag spacing |
| Created | `data/processed/step3_2/train_deduplicated.parquet` | Raw-text deduplicated training set (`20.06 MB`) |
| Created | `data/processed/step3_2/train_leakage_safe.parquet` | Raw-text leakage-safe training set (`19.95 MB`) |
| Created | `data/processed/step3_2/test_official.parquet` | Unmodified official test set snapshot (`19.61 MB`) |
| Created | `data/processed/step3_2/test_overlap_free.parquet` | Supplemental overlap-free test subset (`19.51 MB`) |
| Created | `reports/PHASE3_STEP3.2_DUPLICATE_AND_LEAKAGE_REPORT.md` | This report |

No original IMDb dataset files or Phase 2 reports/notebooks were modified.

## 2. Raw Reconciliation Against Phase 2 EDA

| Check | Verified Actual | Expected EDA Target | Match? |
| --- | ---: | ---: | --- |
| Original training records | `25,000` | `25,000` | Yes |
| Original testing records | `25,000` | `25,000` | Yes |
| Extra duplicates within training | `96` | `96` | Yes |
| Extra duplicates within testing | `199` | `199` | Yes |
| Unique exact train ↔ test overlaps | `123` | `123` | Yes |
| Cross-label conflicts (50k) | `0` | `0` | Yes |

## 3. Prepared Datasets (Raw Text — `clean_text()` NOT Applied Yet)

| Dataset | Rows | Positive (`1`) | Negative (`0`) | Rows Removed | Purpose |
| --- | ---: | ---: | ---: | ---: | --- |
| `train_deduplicated` | **`24,904`** | `12,472` | `12,432` | `96` (within-train dups) | Unique training reviews (keeps first occurrence) |
| `train_leakage_safe` | **`24,781`** | `12,444` | `12,337` | `96 + 123 = 219` | Recommended leakage-free training dataset |
| `test_official` | **`25,000`** | `12,500` | `12,500` | `0` | **Unchanged** official IMDb test benchmark |
| `test_overlap_free` | **`24,877`** | `12,472` | `12,405` | `123` (overlapping train texts) | Supplemental overlap-free evaluation subset |

Saved as **Parquet** files under `data/processed/step3_2/` (gitignored) to preserve raw strings, quotes, and newlines verbatim.

## 4. Data Leakage Prevention Strategy & Evaluation Rationale

- **Zero exact leakage verified:**
  - `train_leakage_safe` ↔ `test_official`: **`0`** overlapping exact reviews.
  - `train_leakage_safe` ↔ `test_overlap_free`: **`0`** overlapping exact reviews.
  - `test_overlap_free` ↔ original `train_df`: **`0`** overlapping exact reviews.
- **Why keep both `test_official` and `test_overlap_free`?**
  - `test_official` (`25,000` rows) ensures direct comparability with published IMDb literature benchmarks.
  - `test_overlap_free` (`24,877` rows) provides a supplemental check verifying that model performance holds on strictly unseen reviews.

## 5. Step 3.1 Minor Issue Fix

Updated `remove_html_tags()` in `src/preprocessing/text_cleaner.py` to remove inline closing tags (`a`, `i`, `b`, `em`, `strong`, `span`, etc.) immediately preceding punctuation (`.,!?;:)`) without inserting a space, fixing `"<a href='http://x'>film</a>."` → `"film."` while keeping `<br />` separation, contractions, negations, and idempotency intact. Added regression test in `tests/test_text_cleaner.py`.

## 6. Unit-Test & Integrity Verification

- **Pytest command:** `python -m pytest -v`
- **Result:** **`34 passed in 2.44s`** (`9` deduplicator tests + `25` text-cleaner tests; `0` failures, `0` warnings).
- **Label integrity:** All 4 prepared datasets contain strictly `{0, 1}` labels, `0` empty reviews, and `0` conflicting labels.
- **Original immutability:** Verified via `pd.testing.assert_frame_equal` that original `train_df`, `test_df`, and `test_official` match byte-for-byte.

## 7. Known Limitations

- Matching uses **exact raw text** only (no fuzzy matching, MinHash, or semantic near-duplicate detection).
- `test_official` intentionally retains its `199` within-test duplicates to preserve the official benchmark.
- No text cleaning, train/validation splitting, tokenization, or model training has been performed yet.
