# Phase 5 – Step 5.2: BERT Tokenizer Analysis Report

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Model / Tokenizer:** `bert-base-uncased` (`BertTokenizerFast`)  
**Scope:** Phase 4 **training (`19,823`)** and **validation (`4,956`)** splits only. Neither test dataset was accessed, and no BERT model weights were downloaded or trained.  
**Status:** **COMPLETE**

---

## 1. Objective

Analyze how the pretrained `bert-base-uncased` WordPiece tokenizer converts cleaned IMDb movie reviews into subword tokens, inspect special-token behavior, measure exact untruncated token-length distributions, and evaluate whether `max_length = 256` discards substantial review content.

## 2. Tokenizer Details

| Property | Value |
| --- | --- |
| Tokenizer Class | `BertTokenizerFast` |
| Fast Tokenizer (`is_fast`) | `True` |
| Vocabulary Size | **`30,522`** (matches Step 5.1 `AutoConfig.vocab_size` exactly) |
| Model Max Input Length | `512` |

### Special Tokens

| Name | Token String | Token ID | Purpose |
| --- | --- | ---: | --- |
| Classification (`cls_token`) | `[CLS]` | `101` | Added at the beginning; final hidden vector summarizes review for classification |
| Separator (`sep_token`) | `[SEP]` | `102` | Added at the end to mark sequence boundary |
| Padding (`pad_token`) | `[PAD]` | `0` | Pads shorter sequences within a batch (ignored by attention mask) |
| Unknown (`unk_token`) | `[UNK]` | `100` | Fallback for characters/symbols outside vocabulary |
| Mask (`mask_token`) | `[MASK]` | `103` | Used during pretraining (Masked Language Modeling); not used for classification inference |

## 3. WordPiece Tokenization & Examples

WordPiece splits uncommon or compound words into known subword pieces prefixed with `##` so the tokenizer never drops rare vocabulary items as `[UNK]`.

- `unbelievable` → `['unbelievable']`
- `cinematography` → `['cinematography']`
- `disappointing` → `['disappointing']`
- `anti-hero` → `['anti', '-', 'hero']`
- `overacted` → `['over', '##act', '##ed']`

### Special-Token Placement (Training Sample)
- Review (`train/neg/...`, truncated preview to 32 tokens for display): begins with **`[CLS]` (`101`)** and ends with **`[SEP]` (`102`)** inserted automatically by the tokenizer (`add_special_tokens=True`).

## 4. Token-Length Distribution (Special Tokens Included, No Truncation)

> **Important:** These are actual `bert-base-uncased` **WordPiece token counts** — **not** whitespace-separated word counts. WordPiece token counts are ~**27%** higher on average than word counts (`mean 297.87 tokens` vs. `~231.7 words`).

| Metric | Training (`n = 19,823`) | Validation (`n = 4,956`) |
| --- | ---: | ---: |
| Minimum | `13` | `17` |
| Maximum | `3,047` | `1,713` |
| Mean | **`297.87`** | **`298.40`** |
| Median (P50) | **`223.0`** | **`219.0`** |
| 75th Percentile (P75) | `362.0` | `360.0` |
| 90th Percentile (P90) | `584.0` | `588.5` |
| 95th Percentile (P95) | `759.0` | `777.0` |
| 99th Percentile (P99) | `1,152.8` | `1,129.4` |

### Percentage Exceeding Sequence-Length Thresholds

| Threshold (tokens) | Train Count (%) | Validation Count (%) |
| --- | ---: | ---: |
| `> 128` | `17,413` (`87.84%`) | `4,385` (`88.48%`) |
| **`> 256`** | **`8,171` (`41.22%`)** | **`2,045` (`41.26%`)** |
| `> 384` | `4,499` (`22.70%`) | `1,125` (`22.70%`) |
| `> 512` | `2,626` (`13.25%`) | `675` (`13.62%`) |

## 5. Truncation Impact Analysis at `max_length = 256`

| Metric | Training (`n = 19,823`) | Validation (`n = 4,956`) |
| --- | ---: | ---: |
| Reviews Truncated (`> 256`) | **`8,171` (`41.22%`)** | **`2,045` (`41.26%`)** |
| Reviews Retained (`≤ 256`) | `11,652` (`58.78%`) | `2,911` (`58.74%`) |
| Avg Tokens Removed (among truncated) | **`229.02`** | **`230.76`** |
| Max Tokens Removed | `2,791` | `1,457` |
| Total Original Tokens | `5,904,580` | `1,478,854` |
| Total Retained Tokens | `4,033,248` | `1,006,959` |
| **Proportion of Original Tokens Retained** | **`68.31%`** | **`68.09%`** |

### Representative Truncated Training Reviews
1. `train/neg/8949_1.txt` (sentiment=`0`): `288` tokens (`32` removed).
2. `train/pos/6223_7.txt` (sentiment=`1`): `407` tokens (`151` removed).
3. `train/pos/7437_10.txt` (sentiment=`1`): `657` tokens (`401` removed).

## 6. Visualizations Created (`reports/figures/phase5/step5_2/`)

1. `01_train_vs_val_token_lengths.png` — Density comparison of train vs. validation token lengths (with `256` and `512` lines).
2. `02_token_length_histogram_256.png` — Training token-length histogram with median and `256`-token cutoff.
3. `03_cumulative_coverage.png` — Cumulative percentage of reviews covered across sequence lengths.
4. `04_truncation_impact_256.png` — Within-256 vs. truncated-over-256 bar chart for train and validation.

## 7. Technical Observations & Practical Trade-Off

- **Is `max_length = 256` reasonable?**
  - **As an initial fast-prototyping baseline on Apple M4 (`16 GB` RAM):** **Yes**, `256` reduces attention compute dramatically (quadratic $O(L^2)$ self-attention makes `256` roughly ~4× faster and lower-memory per batch than `512`).
  - **For maximum sentiment fidelity:** It is **noticeably aggressive** — **`41.2%`** of reviews are truncated (averaging `~230` tokens removed per truncated review), discarding nearly **`32%`** of all corpus tokens. Because reviewers often state their final verdict at the end of long reviews, head-only truncation at `256` can lose crucial sentiment conclusions.
- **No config change made:** Per Step 5.2 rules, `experiments/configs/default.yaml` remains unchanged at `max_length: 256`.
- **Recommendation for Step 5.3 / later experiments:** Keep `256` for fast initial training/smoke tests, and evaluate **`max_length = 512`** (where `~86.7%` of reviews fit with zero truncation) or head+tail truncation in a controlled comparison.

## 8. Files Created / Modified & Test Results

- Created: `src/models/bert/tokenizer_analysis.py`
- Modified: `src/models/bert/__init__.py`
- Created: `tests/test_tokenizer_analysis.py`
- Created (gitignored): `experiments/bert/tokenizer_analysis.json`
- Created: `reports/figures/phase5/step5_2/*.png` (4 figures)
- Created: `reports/PHASE5_STEP5.2_TOKENIZER_ANALYSIS_REPORT.md` (this report)
- Minor benign warning: `runpy` emitted a `RuntimeWarning` when running `python -m src.models.bert.tokenizer_analysis` due to eager submodule import in `src/models/bert/__init__.py` (no impact on results).
- Pytest results: **see completion summary below**.
- **Strict rules verified:** Neither test dataset was accessed; no model weights downloaded; no training performed; `default.yaml` unchanged. Stopped before **Step 5.3**.
