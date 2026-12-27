# Phase 5 – Final Report: BERT Architecture, Tokenization & DataLoaders

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Model:** `bert-base-uncased`  
**Phase Status:** **PASS — COMPLETE & READY FOR PHASE 6 (BERT Fine-Tuning)**

---

## A. Phase Overview

Phase 5 inspected the `bert-base-uncased` Transformer architecture, analyzed IMDb WordPiece token lengths, built a validated reusable tokenization pipeline, and constructed reproducible Apple Silicon-compatible PyTorch DataLoaders — **without downloading model weights, executing a forward pass, or accessing either test dataset**.

| Step | Deliverable | Report | Status |
| --- | --- | --- | --- |
| 5.1 | `AutoConfig` inspection, centralized `bert` YAML config, architecture guide | [PHASE5_STEP5.1_BERT_ARCHITECTURE_REPORT.md](PHASE5_STEP5.1_BERT_ARCHITECTURE_REPORT.md) | **PASS** |
| 5.2 | WordPiece tokenizer analysis, token-length stats, truncation impact, 4 plots | [PHASE5_STEP5.2_TOKENIZER_ANALYSIS_REPORT.md](PHASE5_STEP5.2_TOKENIZER_ANALYSIS_REPORT.md) | **PASS** |
| 5.3 | Reusable tokenization pipeline (`tokenization.py`), lazy `__init__.py` fix | [PHASE5_STEP5.3_TOKENIZATION_PIPELINE_REPORT.md](PHASE5_STEP5.3_TOKENIZATION_PIPELINE_REPORT.md) | **PASS** |
| 5.4 | `IMDbBertDataset`, `BertDataCollator`, `create_bert_dataloaders()`, MPS check | [PHASE5_STEP5.4_DATASET_ENCODING_DATALOADERS_REPORT.md](PHASE5_STEP5.4_DATASET_ENCODING_DATALOADERS_REPORT.md) | **PASS** |
| 5.5 | Comprehensive Phase 5 final audit & regression testing | This report | **PASS** |

---

## B. BERT Architecture (`AutoConfig` JSON Only)

- **Model Identifier:** `bert-base-uncased` (`model_type = "bert"`)
- **Architecture:** Bidirectional Transformer Encoder (`12` layers, `12` attention heads/layer, `hidden_size = 768`, `intermediate_size = 3,072`, `GELU` activation)
- **Vocabulary & Positions:** `vocab_size = 30,522`, `max_position_embeddings = 512`, `type_vocab_size = 2`
- **Analytical Parameter Count:** `109,482,240` (encoder + pooler) + `1,538` (2-class head) = **`109,483,778`** total for `BertForSequenceClassification(num_labels=2)`
- **Planned Classification Head:** `[CLS]` pooled representation (`768`) → linear projection (`768 → 2`) for Negative (`0`) / Positive (`1`).

### Centralized Configuration (`experiments/configs/default.yaml`)

```yaml
bert:
  model_name: bert-base-uncased
  max_length: 256
  num_labels: 2
  random_seed: 42
  num_epochs: 3
  learning_rate: 2.0e-5
  batch_size: 16
```

## C. Tokenizer Analysis (`BertTokenizerFast`)

- **Tokenizer Class:** `BertTokenizerFast` (`is_fast = True`), `vocab_size = 30,522` (exact match with `AutoConfig`), `model_max_length = 512`
- **WordPiece:** Splits uncommon words into subword tokens prefixed with `##` (e.g., `overacted` → `['over', '##act', '##ed']`, `anti-hero` → `['anti', '-', 'hero']`)
- **Special Tokens:** `[CLS]` (`101`), `[SEP]` (`102`), `[PAD]` (`0`), `[UNK]` (`100`), `[MASK]` (`103`)
- **Token-Length Statistics (incl. special tokens, no truncation):**
  - **Train (`19,823`):** min `13`, max `3,047`, mean `297.87`, median `223.0`, P75 `362.0`, P90 `584.0`, P95 `759.0`, P99 `1,152.8`
  - **Validation (`4,956`):** min `17`, max `1,713`, mean `298.40`, median `219.0`, P75 `360.0`, P90 `588.5`, P95 `777.0`, P99 `1,129.4`
- **Truncation Impact at `max_length = 256`:**
  - **Train:** `8,171` (`41.22%`) truncated; avg `229.02` tokens removed; `68.31%` of corpus tokens retained.
  - **Validation:** `2,045` (`41.26%`) truncated; avg `230.76` tokens removed; `68.09%` of corpus tokens retained.
  - **Exceeding `512` tokens:** `13.25%` (train) / `13.62%` (val).

## D. Tokenization Pipeline (`src/models/bert/tokenization.py`)

- Provides `load_tokenization_config()`, `tokenize_review()`, `tokenize_batch()`, `validate_tokenized_outputs()`, and `validate_labels()`.
- Returns `input_ids`, `attention_mask`, and `token_type_ids` (all `0`s for single-segment reviews).
- Supports `padding="none"`, `padding="dynamic"` (`"longest"`), and `padding="max_length"`.
- Validates vocab bounds `[0, 30521]`, mask values strictly `{0, 1}`, `PAD == 0` / non-`PAD == 1`, matching lengths, `<= max_length`, and `[CLS]`/`[SEP]` placement.

## E. Dataset & DataLoaders (`dataset.py`, `data_loader.py`)

- **`IMDbBertDataset`:** Returns `torch.long` tensors (`input_ids`, `attention_mask`, `token_type_ids`, `labels` in `{0, 1}`).
- **`BertDataCollator`:** Dynamic padding to longest sequence in batch (capped at `256`), `pad_token_id = 0`, mask padded with `0`.
- **Train DataLoader:** `19,823` reviews, **`1,239`** batches (`batch_size = 16`, `shuffle = True`, seeded `torch.Generator(42)`, `drop_last = False`, final partial batch = **`15`**, `num_workers = 0`).
- **Validation DataLoader:** `4,956` reviews, **`310`** batches (`batch_size = 16`, `shuffle = False`, `drop_last = False`, final partial batch = **`12`**, `num_workers = 0`).
- Reproducible train shuffling (seed `42`) and deterministic validation ordering verified.

## F. Device Compatibility

- Active device: **`mps`** (Apple Silicon `arm64`, Apple M4; MPS built = `True`, available = `True`, CUDA = `False`).
- CPU fallback supported; no CUDA assumptions; datasets stay on CPU.
- Verified transferring a full training batch to `mps` while preserving shapes and `torch.long` dtypes.

## G. Testing & Package Audit

- **Pytest command:** `python -m pytest -v`
- **Result:** **`105 passed in 12.08s`** (`0` failed, `0` skipped, **`0` warnings**).
- **Submodule `runpy` check:** All 5 `src.models.bert` submodules passed under `-W error::RuntimeWarning` with zero warnings.
- **Inventory:** All `15/15` expected Phase 5 source, test, and step-report files verified present.

## H. Data Integrity Confirmation

- `git status --short` shows only Phase 5 files plus `experiments/configs/default.yaml`.
- Original raw IMDb data, Phase 3 processed datasets, Phase 4 splits, and Phase 4 traditional ML artifacts remain **unchanged**.
- Neither `test_official_cleaned.parquet` nor `test_overlap_free_cleaned.parquet` was accessed.
- No BERT model weights were downloaded, no forward pass was executed, and no training loop was created.

## I. Limitations & Phase 6 Preparation

- Current `max_length` is `256`, which truncates **`~41.2%`** of reviews (losing `~31.7%` of corpus tokens). Comparing `256` vs. `512` (or head+tail truncation) is recommended in later experiments if Apple M4 memory/compute permits.
- Full `bert-base-uncased` model weights will be downloaded for the first time in Phase 6 when fine-tuning begins.

## J. Final Verdict

**PASS — Phase 5 (BERT Architecture, Tokenization & DataLoaders) is COMPLETE.** All checks, regression tests, and integrity audits passed with zero errors and zero warnings. Stopped before **Phase 6** awaiting review and approval.
