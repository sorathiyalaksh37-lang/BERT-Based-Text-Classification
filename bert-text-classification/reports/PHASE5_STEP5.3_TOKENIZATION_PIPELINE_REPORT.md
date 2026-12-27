# Phase 5 – Step 5.3: BERT Tokenization Pipeline Report

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Model / Tokenizer:** `bert-base-uncased` (`BertTokenizerFast`, `max_length = 256`)  
**Status:** **COMPLETE** (`97/97` unit tests passed; `runpy RuntimeWarning` fixed; no model weights downloaded; neither test dataset accessed)

---

## 1. Objective

Build and validate a modular, reusable WordPiece tokenization pipeline (`src/models/bert/tokenization.py`) that converts raw/cleaned IMDb review strings into validated BERT numerical inputs (`input_ids`, `attention_mask`, `token_type_ids`) ready for DataLoader creation in Step 5.4 — without loading BERT model weights or creating DataLoaders yet.

## 2. Pipeline Architecture

```text
Raw / Cleaned Review Text (str or Sequence[str])
    │
    ▼
Centralized Config (experiments/configs/default.yaml -> bert.model_name, bert.max_length=256)
    │
    ▼
AutoTokenizer.from_pretrained("bert-base-uncased", use_fast=True)
    │  • add_special_tokens=True   ([CLS], [SEP])
    │  • truncation=True           (max_length=256)
    │  • padding: 'none' | 'dynamic' ('longest') | 'max_length'
    │
    ▼
Output Dict: {input_ids, attention_mask, token_type_ids}
    │
    ▼
validate_tokenized_outputs() (keys, lengths, vocab bounds, mask 0/1, PAD=0, [CLS]/[SEP])
```

## 3. Files Created & Modified

| Action | Path | Purpose |
| --- | --- | --- |
| Created | `src/models/bert/tokenization.py` | Reusable single-review and batch tokenization pipeline with strict validation |
| Modified | `src/models/bert/__init__.py` | Converted to PEP 562 lazy `__getattr__` exports (fixes `runpy RuntimeWarning`) |
| Created | `tests/test_tokenization.py` | `11` unit & regression tests covering all tokenization behaviors and warning fix |
| Created | `reports/PHASE5_STEP5.3_TOKENIZATION_PIPELINE_REPORT.md` | This report |

No Phase 1–4 datasets, artifacts, `default.yaml`, or test datasets were modified or accessed.

## 4. Tokenizer Loading Process

`load_tokenization_config()` reads `(model_name, max_length)` directly from `experiments/configs/default.yaml` (`"bert-base-uncased"`, `256`). It reuses `load_bert_tokenizer()` from `src/models/bert/tokenizer_analysis.py` (`AutoTokenizer.from_pretrained(..., use_fast=True)`). Neither `AutoModel` nor `AutoModelForSequenceClassification` is imported or loaded.

## 5. Single-Review Tokenization (`tokenize_review`)

- Accepts a single `str` (raises `TypeError` for non-strings).
- Defaults to `padding="none"` so individual reviews stay compact until batched dynamically.
- Returns `dict[str, list[int]]` with `input_ids`, `attention_mask`, and `token_type_ids`.
- Handles empty strings cleanly (`[CLS], [SEP]` → `[101, 102]`, mask `[1, 1]`, type IDs `[0, 0]`).

## 6. Batch Tokenization (`tokenize_batch`)

- Accepts a non-empty sequence of strings (raises `TypeError`/`ValueError` on invalid or empty input).
- Defaults to `padding="dynamic"` (`"longest"`), padding every sequence in the batch to the longest sequence in that batch (capped at `max_length`).
- Also supports `padding="none"` (variable length) and `padding="max_length"` (exactly `256`).
- Returns `dict[str, list[list[int]]]`.

## 7. Special-Token Handling

Special tokens are inserted **automatically** by Hugging Face (`add_special_tokens=True`), never manually concatenated:
- `[CLS]` (`101`) is placed at index `0`.
- `[SEP]` (`102`) is placed immediately after the last active review token.
- `[PAD]` (`0`) is appended only when padding is requested.
- `token_type_ids` is returned natively by `BertTokenizerFast` as all `0`s for single-segment reviews (with a fallback helper `_ensure_token_type_ids()` for consistent behavior).

## 8. Truncation Behavior

With `truncation=True` and `max_length=256`:
- Reviews longer than `256` tokens are truncated to exactly **`256`** tokens (preserving `[CLS]` at position `0` and `[SEP]` at position `255`).
- No returned sequence can ever exceed `max_length`.
- `max_length=256` remains unchanged in `experiments/configs/default.yaml`.

## 9. Dynamic vs. Fixed-Length Padding

| Mode | Call | Sequence Lengths (Batch of 71 & 11 tokens) | Trade-off |
| --- | --- | --- | --- |
| **No padding** | `padding="none"` | `[71, 11]` | Most compact for caching individual samples |
| **Dynamic padding** | `padding="dynamic"` | `[71, 71]` | Best for DataLoaders: minimizes wasted compute on `[PAD]` tokens |
| **Fixed-length** | `padding="max_length"` | `[256, 256]` | Uniform tensor shapes across all batches; wastes compute on short reviews |

## 10. Attention Mask Explanation

The `attention_mask` tells BERT which positions are **real content** vs. **filler padding**:
- **`1`** — Real token (including `[CLS]` and `[SEP]`); BERT attends to this position.
- **`0`** — `[PAD]` filler token; BERT ignores this position during self-attention.

Every padded position is strictly validated to have `attention_mask == 0`, and every non-padded position must have `attention_mask == 1`.

## 11. Beginner-Friendly Glossary

| Concept | Simple Explanation |
| --- | --- |
| **Tokenization** | Splitting raw text into smaller pieces (WordPiece subwords), e.g., `"overacted"` → `["over", "##act", "##ed"]`. |
| **Encoding** | Mapping each token string to its integer ID in BERT's vocabulary (`"maybe"` → `2672`) plus adding `[CLS]`/`[SEP]`. |
| **Truncation** | Shortening reviews longer than `max_length` (`256`) so they fit inside BERT's fixed memory budget. |
| **Padding** | Appending `[PAD]` (`0`) tokens to shorter reviews so all sequences in a batch form a neat rectangular matrix. |
| **Dataset Encoding** | Wrapping the tokenized reviews and their binary labels (`0`/`1`) into a PyTorch `Dataset` object. |
| **DataLoader Creation** | Grouping a `Dataset` into shuffled mini-batches (e.g., size `16`) with dynamic padding for training/evaluation. |

## 12. Training-Only Tokenization Examples

*(Generated strictly from `data/processed/phase4/train.parquet`; no validation or test examples used.)*

| File | Label | Orig Tokens | After Trunc | Truncated? | First 6 Tokens | Last 3 Tokens |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `train/pos/3959_9.txt` | `1` | `71` | `71` | No | `['[CLS]', 'maybe', 'one', 'of', 'the', 'most']` | `['##v', '!', '[SEP]']` |
| `train/neg/8949_1.txt` | `0` | `288` | `256` | **Yes** | `['[CLS]', 'a', 'few', 'weeks', 'ago', ',']` | `['the', 'rest', '[SEP]']` |
| `train/pos/6223_7.txt` | `1` | `407` | `256` | **Yes** | `['[CLS]', 'from', 'a', 'modern', 'sen', '##sibility']` | `['last', 'dance', '[SEP]']` |

Batch padding demo (71-token training review + 11-token short review):
- **Dynamic padding:** lengths `[71, 71]`, active masks `[71, 11]`
- **Fixed padding:** lengths `[256, 256]`, active masks `[71, 11]`
- **`token_type_ids` present:** `True`

## 13. Test Results & Warning Status

- **Command:** `python -m pytest -v`
- **Result:** **`97 passed in 9.15s`** (`11` new tokenization tests + `86` existing; `0` failed, `0` warnings).
- **`runpy RuntimeWarning`:** **Fixed** via PEP 562 lazy exports in `src/models/bert/__init__.py` and verified by `test_package_exports_and_no_runpy_warning` running with `-W error::RuntimeWarning`.

## 14. Known Limitations & Preparation for Step 5.4

- `max_length=256` truncates `~41.2%` of reviews (per Step 5.2) using head-only truncation. Evaluating `512` tokens or head+tail truncation remains a recommended future experiment.
- DataLoaders, PyTorch `Dataset` wrappers, and BERT training loops are **not** built yet — these belong to **Step 5.4**. Stopped here awaiting review.
