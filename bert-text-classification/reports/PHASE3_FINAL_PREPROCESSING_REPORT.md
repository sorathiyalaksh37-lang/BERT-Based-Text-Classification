# Phase 3 – Final Text Preprocessing Report

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Cleaning Version:** `conservative_v1`  
**Status:** **COMPLETE – Ready for Phase 4 (Model Development)** (`45/45` unit tests passed)

Individual Phase 3 step reports:
- [PHASE3_STEP3.1_TEXT_CLEANER_REPORT.md](PHASE3_STEP3.1_TEXT_CLEANER_REPORT.md)
- [PHASE3_STEP3.2_DUPLICATE_AND_LEAKAGE_REPORT.md](PHASE3_STEP3.2_DUPLICATE_AND_LEAKAGE_REPORT.md)
- [PHASE3_STEP3.3_DATASET_TEXT_CLEANING_REPORT.md](PHASE3_STEP3.3_DATASET_TEXT_CLEANING_REPORT.md)
- [PHASE3_STEP3.4_CLEANED_TEXT_VALIDATION_REPORT.md](PHASE3_STEP3.4_CLEANED_TEXT_VALIDATION_REPORT.md)

---

## 1. Phase 3 Objectives

Build, validate, and finalize a conservative, reproducible, leakage-aware IMDb text-preprocessing pipeline suitable for both traditional ML (TF-IDF) baselines and fine-tuned BERT models — without modifying original raw IMDb files or removing sentiment-bearing cues.

## 2. Text-Cleaning Implementation (`src/preprocessing/text_cleaner.py`)

`clean_text()` (cleaning version `conservative_v1`) applies four idempotent steps in order:
1. `decode_html_entities()` — unescapes `&amp;`, `&quot;`, `&#39;`, etc.
2. `remove_html_tags()` — strips HTML formatting tags (replacing block tags like `<br />` with spaces; removing inline closing tags immediately before punctuation without adding a space, e.g., `<a>film</a>.` → `film.`).
3. `normalize_encoding_artifacts()` — maps Windows-1252 C1 bytes (`\x85`, `\x91`–`\x94`, `\x96`–`\x97`, `\xa0`) and strips control characters while keeping valid Unicode (`café`, `Amélie`, `cliché`, `naïve`).
4. `normalize_whitespace()` — collapses runs of whitespace and trims leading/trailing spaces.

Preserved intentionally: contractions, negations, punctuation, word-internal hyphens, casing, stopwords, numbers, repeated letters, and full word forms. `clean_dataframe()` applies `clean_text()` non-destructively.

## 3. Duplicate Handling Strategy (`src/preprocessing/dataset_deduplicator.py`)

Exact raw-text matching only (no fuzzy matching or embeddings):
- Within-train exact duplicates removed (keeping first occurrence): **`96`** (`25,000 → 24,904`).
- Within-test exact duplicates retained in official test benchmark: **`199`** (`25,000` rows preserved).
- Cross-label conflicts across all 50,000 reviews: **`0`**.

## 4. Leakage Prevention Strategy

- **`123`** unique exact reviews overlap between original `train_df` and `test_df` (`95` negative, `28` positive).
- `train_leakage_safe` excludes those `123` overlapping reviews (`24,904 → 24,781`).
- `test_overlap_free` provides a supplemental test subset excluding those `123` reviews (`25,000 → 24,877`).
- `test_official` (`25,000`) remains completely untouched for literature benchmark comparability.

## 5. Dataset Preparation Statistics

| Dataset (`data/processed/step3_3/`) | Rows | Pos (`1`) | Neg (`0`) | Changed (`%`) | Chars Removed | Post-Clean Dups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train_leakage_safe_cleaned.parquet` | **`24,781`** | `12,444` | `12,337` | `14,720` (`59.40%`) | `561,102` | `2` (same-label) |
| `train_deduplicated_cleaned.parquet` | **`24,904`** | `12,472` | `12,432` | `14,792` (`59.40%`) | `564,234` | `2` (same-label) |
| `test_official_cleaned.parquet` | **`25,000`** | `12,500` | `12,500` | `14,718` (`58.87%`) | `555,787` | `201` (`199 + 2`) |
| `test_overlap_free_cleaned.parquet` | **`24,877`** | `12,472` | `12,405` | `14,646` (`58.87%`) | `552,655` | `201` (`199 + 2`) |

## 6. Cleaning Validation Results

- Remaining genuine HTML tags / entities: **`0`** (only literal false positives `&A;`, `&H;`, `&E;`).
- Remaining repeated or leading/trailing whitespace: **`0`**.
- Empty reviews after cleaning: **`0`**.
- Sentiment cues preserved (`train_leakage_safe`): `don't` (`6,219`), `didn't` (`3,407`), `isn't` (`2,562`), `I've` (`2,619`), `not` (`14,817`), `never` (`4,976`), `no` (`8,148`), `!` (`8,520`), `?` (`7,316`), digits (`14,042`), accented Unicode (`1,510`) — all `diff = 0`.
- Exact post-cleaning overlap:
  - `train_leakage_safe_cleaned` ↔ `test_official_cleaned`: **`0`**
  - `train_leakage_safe_cleaned` ↔ `test_overlap_free_cleaned`: **`0`**
- Two same-sentiment pairs became identical after cleaning `<br /><br />` / extra space differences (`0` label conflicts; preserved, not removed).

## 7. Final Dataset Selection

| Role | Selected File | Rows | Rationale |
| --- | --- | ---: | --- |
| **Training (Recommended)** | `train_leakage_safe_cleaned.parquet` | `24,781` | Zero exact duplicates (pre-clean) and zero exact overlap with test |
| **Official Evaluation** | `test_official_cleaned.parquet` | `25,000` | Preserves the standard IMDb benchmark for fair comparison |
| **Supplemental Evaluation** | `test_overlap_free_cleaned.parquet` | `24,877` | Verifies performance strictly on unseen reviews |
| **Audit / Comparison** | `train_deduplicated_cleaned.parquet` | `24,904` | Retained for comparison and reproducibility audits |

All original raw IMDb files and Step 3.2 raw Parquet files remain untouched.

## 8. Unified Dataset Loading Utility (`src/preprocessing/dataset_loader.py`)

Provides validated, read-only loading without re-running `clean_text()`:
- `load_train_dataset(path=CLEANED_TRAIN_PATH, return_xy=False)`
- `load_train_dedup_audit_dataset(path=CLEANED_TRAIN_DEDUP_PATH, return_xy=False)`
- `load_test_official_dataset(path=CLEANED_TEST_OFFICIAL_PATH, return_xy=False)`
- `load_test_overlap_free_dataset(path=CLEANED_TEST_OVERLAP_FREE_PATH, return_xy=False)`
- `load_cleaned_parquet(path, return_xy=False)` and `validate_cleaned_dataset(df)`

Centralized configuration added to both `src/config/settings.py` and `experiments/configs/default.yaml` (`preprocessing` section: `cleaning_version: conservative_v1`, paths, column names, `positive_label: 1`, `negative_label: 0`).

## 9. Traditional ML Compatibility

- TF-IDF vectorizers operate directly on `train_leakage_safe_cleaned.parquet` text.
- Vocabulary/IDF statistics must be fitted **strictly on training data only**, then applied via `.transform()` to validation and test splits.
- Light optional ablations (e.g., lowercasing, n-grams, stopword tests) can be evaluated inside scikit-learn pipelines without modifying the saved datasets.

## 10. BERT Compatibility

- Feed the finalized cleaned text directly into the Hugging Face `bert-base-uncased` WordPiece tokenizer.
- Do **not** manually remove stopwords or stem words; contractions, negations, punctuation, and full word forms are preserved for contextual self-attention.
- Actual WordPiece token lengths must be measured before finalizing truncation and sequence length (`max_seq_length: 256` in `default.yaml` is only an initial configurable baseline, not a final verified choice).

## 11. Unit-Test Results & Final Pipeline Validation

- **Pytest command:** `python -m pytest -v`
- **Result:** **`45 passed in 3.20s`** (`0` failed, `0` warnings)
  - `tests/test_text_cleaner.py`: `27` passed
  - `tests/test_dataset_deduplicator.py`: `9` passed
  - `tests/test_dataset_loader.py`: `9` passed
- **Final pipeline validation script:** Confirmed YAML config matches `TEXT_CLEANING_VERSION = "conservative_v1"`, all 4 Parquet files load cleanly with exact row counts, valid `{0, 1}` labels, `0` empty reviews, repeated loading equality, and `0` exact overlap between training and both test datasets.

## Conclusion

**Phase 3 – Text Preprocessing is COMPLETE.** The project has a clean, tested, reproducible, leakage-aware preprocessing pipeline and finalized datasets ready for model development in Phase 4.
