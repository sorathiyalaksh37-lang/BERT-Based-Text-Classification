# Phase 1 – Step 1.4: IMDb Dataset Verification and Integrity Analysis Report

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Dataset Root:** `bert-text-classification/data/raw/aclImdb/`  
**Integrity Status:** **PASS (with documented exact duplicates in the official IMDb release)**

## 1. Audit Methodology

A read-only Python audit script was executed using `bert-text-classification/.venv/bin/python` (`Python 3.11.15`). No original files were modified, deleted, cleaned, or split.

- **Structure:** Verified existence of archive, dataset root, `README`, and all split directories.
- **Counts:** Enumerated all files in each split directory and compared against expected IMDb counts.
- **Integrity:** Read all **100,000** review files (`train/pos`, `train/neg`, `train/unsup`, `test/pos`, `test/neg`) as raw bytes and decoded strictly as UTF-8. Checked for unreadable files, 0-byte files, whitespace-only files, UTF-8 errors, null bytes, and non-`.txt` extensions.
- **Label Verification:** Checked filename pattern `^(\d+)_(\d+)\.txt$` and verified star rating ranges against folder labels (`pos`: 7–10, `neg`: 1–4), alongside inspecting representative samples.
- **Duplicate Analysis:** Computed SHA-256 hashes of exact raw UTF-8 text for all 50,000 labeled reviews within each split and across splits (including cross-label checks). Separately checked exact normalized text (`lowercased + collapsed whitespace`).
- **Review Lengths:** Calculated min, max, mean, and median character counts and whitespace-split word counts for each split and combined sentiment classes.

## 2. Directory Verification

- Original archive `bert-text-classification/data/aclImdb_v1.tar`: **Present** (`298,168,320` bytes)
- Dataset root `bert-text-classification/data/raw/aclImdb/`: **Present**
- `README`: **Present** (`4,037` bytes)

Observed structure:
- `aclImdb/`: `README`, `imdb.vocab`, `imdbEr.txt`, `train/`, `test/`
- `aclImdb/train/`: `pos/`, `neg/`, `unsup/`, `labeledBow.feat`, `unsupBow.feat`, `urls_pos.txt`, `urls_neg.txt`, `urls_unsup.txt`
- `aclImdb/test/`: `pos/`, `neg/`, `labeledBow.feat`, `urls_pos.txt`, `urls_neg.txt`

## 3. Expected vs. Actual File Counts

| Directory | Actual | Expected | Difference | Subdirectories |
| --- | ---: | ---: | ---: | ---: |
| `train/pos/` | **12,500** | 12,500 | 0 | 0 |
| `train/neg/` | **12,500** | 12,500 | 0 | 0 |
| `train/unsup/` | **50,000** | 50,000 | 0 | 0 |
| `test/pos/` | **12,500** | 12,500 | 0 | 0 |
| `test/neg/` | **12,500** | 12,500 | 0 | 0 |
| **Total Labeled** | **50,000** | **50,000** | **0** | **0** |
| **Total (incl. `unsup`)** | **100,000** | **100,000** | **0** | **0** |

## 4. File Integrity Results (All 100,000 Files)

| Check | Count | Status |
| --- | ---: | --- |
| Unreadable files | 0 | PASS |
| Empty (0-byte) files | 0 | PASS |
| Whitespace-only files | 0 | PASS |
| UTF-8 encoding errors | 0 | PASS |
| Unexpected file extensions (non-`.txt`) | 0 | PASS |
| Files containing null bytes (`\x00`) | 0 | PASS |

## 5. Label Verification

All 50,000 labeled files match the expected `<review_id>_<rating>.txt` pattern (**0** non-matching filenames). All ratings fall strictly within the expected folder sentiment range (**0** out-of-range ratings).

| Split | Rating Distribution | Out-of-Range |
| --- | --- | ---: |
| `train/pos` | `{7: 2,496, 8: 3,009, 9: 2,263, 10: 4,732}` | 0 |
| `train/neg` | `{1: 5,100, 2: 2,284, 3: 2,420, 4: 2,696}` | 0 |
| `test/pos` | `{7: 2,307, 8: 2,850, 9: 2,344, 10: 4,999}` | 0 |
| `test/neg` | `{1: 5,022, 2: 2,302, 3: 2,541, 4: 2,635}` | 0 |

Representative samples inspected (first two sorted files per folder):
- `train/pos`: `0_9.txt` (806 chars, 140 words), `10000_8.txt` (2,366 chars, 428 words)
- `train/neg`: `0_3.txt` (655 chars, 112 words), `10000_4.txt` (4,466 chars, 801 words)
- `test/pos`: `0_10.txt` (794 chars, 152 words), `10000_7.txt` (2,004 chars, 344 words)
- `test/neg`: `0_2.txt` (900 chars, 168 words), `10000_4.txt` (1,323 chars, 234 words)

## 6. Duplicate Analysis (Labeled Splits)

No duplicates were removed.

### Within-Split Exact Text Duplicates

| Split | Total Files | Unique Texts | Extra Duplicate Files | Duplicate Groups |
| --- | ---: | ---: | ---: | ---: |
| `train/pos` | 12,500 | 12,472 | **28** | 28 |
| `train/neg` | 12,500 | 12,432 | **68** | 64 |
| `test/pos` | 12,500 | 12,440 | **60** | 54 |
| `test/neg` | 12,500 | 12,361 | **139** | 137 |
| **Train Overall** | 25,000 | 24,904 | **96** | — |
| **Test Overall** | 25,000 | 24,801 | **199** | — |
| **All 50k Labeled** | 50,000 | **49,582** | **418** | — |

### Cross-Split Exact Text Overlap

| Split Pair | Shared Unique Exact Texts |
| --- | ---: |
| `train/pos` ↔ `train/neg` | **0** |
| `test/pos` ↔ `test/neg` | **0** |
| `train/pos` ↔ `test/pos` | **28** |
| `train/neg` ↔ `test/neg` | **95** |
| `train/pos` ↔ `test/neg` | **0** |
| `train/neg` ↔ `test/pos` | **0** |
| **Train ↔ Test Overall** | **123** |

### Exact Duplicates vs. Near-Duplicates

- **Normalized-text exact check** (lowercased + collapsed whitespace): Produced the exact same unique counts (`12,472`, `12,432`, `12,440`, `12,361`) and the same `123` train↔test overlap as raw exact matching — meaning there are **0** additional case/whitespace-only duplicates.
- **Fuzzy / semantic near-duplicates:** Not measured in this integrity audit (would require fuzzy similarity / MinHash / embeddings) and are distinct from the exact duplicate counts above.

## 7. Review Length Statistics

| Scope | Chars (Min) | Chars (Max) | Chars (Mean) | Chars (Median) | Words (Min) | Words (Max) | Words (Mean) | Words (Median) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train/pos` | 70 | 13,704 | 1,347.16 | 982.0 | 12 | 2,470 | 236.71 | 174.0 |
| `train/neg` | 52 | 8,969 | 1,302.98 | 976.5 | 10 | 1,522 | 230.87 | 174.0 |
| `test/pos` | 65 | 12,988 | 1,302.44 | 954.0 | 10 | 2,278 | 228.99 | 170.0 |
| `test/neg` | 32 | 6,385 | 1,285.15 | 970.0 | 4 | 1,090 | 228.06 | 173.5 |
| **ALL POSITIVE** | 65 | 13,704 | 1,324.80 | 968.0 | 10 | 2,470 | 232.85 | 172.0 |
| **ALL NEGATIVE** | 32 | 8,969 | 1,294.06 | 973.0 | 4 | 1,522 | 229.46 | 174.0 |
| **ALL LABELED** | 32 | 13,704 | 1,309.43 | 970.0 | 4 | 2,470 | 231.16 | 173.0 |

## 8. Issues Identified

1. **Exact Duplicates (Known IMDb Property):** `418` extra duplicate files exist across the `50,000` labeled reviews (`96` within train, `199` within test, and `123` unique exact texts shared between train and test). None were removed. This is important to account for during evaluation/leakage analysis in later steps.
2. **No Cross-Label Conflicts:** `0` exact duplicate texts appear with conflicting `pos`/`neg` labels.
3. **No Structural, Encoding, or Empty-File Issues:** All `100,000` files decoded cleanly as UTF-8 `.txt` files with zero errors.

## 9. Final Integrity Conclusion

The extracted IMDb dataset at `data/raw/aclImdb/` is **structurally complete, readable, properly labeled, and UTF-8 clean** across all 100,000 files. Exact duplicate texts (`418` extra duplicate files; `123` unique texts overlapping train and test) are verified and documented without modifying the raw dataset. The dataset is **ready for Step 1.5**.
