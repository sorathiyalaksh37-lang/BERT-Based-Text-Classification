# Phase 1 – Step 1.3: Dataset Collection Report

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Status:** Completed (Verified exact counts, archive integrity, and extraction)

## 1. Dataset Source

- **Dataset:** IMDb Large Movie Review Dataset v1.0 (`aclImdb_v1`)
- **Official Source:** https://ai.stanford.edu/~amaas/data/sentiment/
- **Provisioning Note:** The user placed the uncompressed POSIX tar archive directly at `bert-text-classification/data/aclImdb_v1.tar`. No duplicate download was performed, and the original archive was left untouched.

## 2. Archive Details & Integrity Verification

| Property | Value |
| --- | --- |
| Archive Path | `bert-text-classification/data/aclImdb_v1.tar` |
| Archive Format | POSIX tar archive (GNU) |
| File Size | `298,168,320` bytes (`284.36 MiB`) |
| `tarfile.is_tarfile()` | `True` |
| Total Archive Members | `100,019` |
| Top-Level Entry | `aclImdb/` |
| Required Subdirectories Present | `train/pos`, `train/neg`, `train/unsup`, `test/pos`, `test/neg` (all `True`) |
| Integrity Status | **Valid** (opened and read completely without errors) |

## 3. Extraction Details

- **Extraction Method:** Python `tarfile.open(..., "r:")` with `filter="data"` using `.venv` Python `3.11.15`.
- **Destination Directory:** `bert-text-classification/data/raw/`
- **Resulting Dataset Root:** `bert-text-classification/data/raw/aclImdb/`
- **Duplicate Extraction:** None (original archive remains intact at `data/aclImdb_v1.tar`).
- **Additional Directory Created:** `bert-text-classification/data/processed/` (empty, reserved for future steps).

## 4. Dataset Folder Structure

```text
bert-text-classification/data/
├── .gitkeep
├── aclImdb_v1.tar          # Original user-provided archive (unchanged)
├── processed/              # Created for future processed outputs (empty)
└── raw/
    └── aclImdb/
        ├── README
        ├── imdb.vocab
        ├── imdbEr.txt
        ├── test/
        │   ├── neg/        # 12,500 .txt reviews
        │   └── pos/        # 12,500 .txt reviews
        └── train/
            ├── neg/        # 12,500 .txt reviews
            ├── pos/        # 12,500 .txt reviews
            └── unsup/      # 50,000 .txt reviews
```

## 5. Exact Review Counts

| Split / Folder | Expected | Found (`.txt`) | Total Files | Status |
| --- | ---: | ---: | ---: | --- |
| `train/pos/` | 12,500 | **12,500** | 12,500 | Match |
| `train/neg/` | 12,500 | **12,500** | 12,500 | Match |
| `train/unsup/` | 50,000 | **50,000** | 50,000 | Match |
| `test/pos/` | 12,500 | **12,500** | 12,500 | Match |
| `test/neg/` | 12,500 | **12,500** | 12,500 | Match |
| **Total Labeled** | **50,000** | **50,000** | **50,000** | **Exact Match** |
| **Total (incl. unsup)** | **100,000** | **100,000** | **100,000** | **Exact Match** |

## 6. Sample Review Inspection

- **File Format:** Plain text (`.txt`), named `<review_id>_<rating>.txt` (e.g., `0_9.txt`, `0_3.txt`).
- **Text Encoding:** UTF-8 (all inspected files decoded cleanly as UTF-8).
- **Label Representation:** Binary sentiment labels are represented by the parent folder name (`pos/` = positive, `neg/` = negative; `unsup/` = unlabeled). Individual filenames also encode the original star rating (`1–4` for negative, `7–10` for positive).
- **Modifications Made:** None — original review text was left completely untouched.

### Positive Samples (`train/pos/`)

| File | Bytes | Chars | Words | Opening Preview |
| --- | ---: | ---: | ---: | --- |
| `0_9.txt` | 806 | 806 | 140 | *"Bromwell High is a cartoon comedy. It ran at the same time as some other programs about school life, such as "Teachers"..."* |
| `10000_8.txt` | 2,366 | 2,366 | 428 | *"Homelessness (or Houselessness as George Carlin stated) has been an issue for years but never a plan to help those on the street..."* |
| `10001_10.txt` | 841 | 841 | 147 | *"Brilliant over-acting by Lesley Ann Warren. Best dramatic hobo lady I have ever seen, and love scenes in clothes warehouse..."* |

### Negative Samples (`train/neg/`)

| File | Bytes | Chars | Words | Opening Preview |
| --- | ---: | ---: | ---: | --- |
| `0_3.txt` | 655 | 655 | 112 | *"Story of a man who has unnatural feelings for a pig. Starts out with a opening scene that is a terrific example of absurd comedy..."* |
| `10000_4.txt` | 4,466 | 4,466 | 801 | *"Airport '77 starts as a brand new luxury 747 plane is loaded up with valuable paintings & such belonging to rich businessman..."* |
| `10001_4.txt` | 807 | 807 | 141 | *"This film lacked something I couldn't put my finger on at first: charisma on the part of the leading actress..."* |

## 7. Errors or Warnings

- **No errors.**
- **Note:** The user-provided archive was named `aclImdb_v1.tar` (uncompressed POSIX tar) rather than `aclImdb_v1.tar.gz`, and was located directly in `data/` rather than `data/raw/`. It was verified intact and extracted directly to `data/raw/aclImdb/` without overwriting, moving, or re-downloading the original file.
