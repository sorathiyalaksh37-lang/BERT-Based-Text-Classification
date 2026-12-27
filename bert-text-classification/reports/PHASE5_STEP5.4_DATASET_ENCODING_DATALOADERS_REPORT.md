# Phase 5 – Step 5.4: Dataset Encoding and PyTorch DataLoaders Report

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Model / Tokenizer:** `bert-base-uncased` (`BertTokenizerFast`, `max_length = 256`)  
**Status:** **COMPLETE** (`105/105` unit tests passed; `0` warnings; MPS verified; no model weights downloaded; neither test dataset accessed)

---

## 1. Objective

Implement a reproducible, Apple Silicon-compatible PyTorch dataset encoding and DataLoader pipeline for the IMDb training (`19,823`) and validation (`4,956`) splits, ready for BERT fine-tuning in Phase 6 — without downloading BERT model weights or running a forward pass.

## 2. Complete Data Flow

```text
IMDb Review (cleaned Parquet: train.parquet / validation.parquet)
    │
    ▼
BertTokenizerFast ("bert-base-uncased", truncation=True, max_length=256)
    │
    ▼
Encoded Tensors (input_ids, attention_mask, token_type_ids, labels — torch.long)
    │
    ▼
IMDbBertDataset (variable unpadded sequences, strictly {0, 1} labels)
    │
    ▼
BertDataCollator (dynamic padding to longest sequence in batch, PAD=0, mask=0)
    │
    ▼
PyTorch DataLoader (batch_size=16, drop_last=False, num_workers=0)
    │
    ▼
Ready for BERT (batches moved lazily to MPS / CPU during training)
```

## 3. PyTorch Dataset (`src/models/bert/dataset.py`)

`IMDbBertDataset(Dataset)` pre-tokenizes reviews in batches (`padding=False`, `truncation=True`, `max_length=256`, `add_special_tokens=True`) and validates:
- Non-empty input sequences.
- Equal `texts` and `labels` lengths.
- All texts are `str`.
- All labels are strictly integers in `{0, 1}` (`0` = negative, `1` = positive) via `validate_labels()`.

Each `__getitem__(idx)` returns four `torch.long` tensors:
- `input_ids`: `[seq_len]`
- `attention_mask`: `[seq_len]` (all `1`s prior to padding)
- `token_type_ids`: `[seq_len]` (all `0`s for single-segment reviews)
- `labels`: scalar tensor

## 4. Dynamic Padding Collator (`BertDataCollator`)

- Default `padding_mode="dynamic"`: pads every batch only to `min(longest_in_batch, max_length)`.
  - Verified on synthetic lengths `(71, 120, 200)` → padded batch shape **`(3, 200)`** (not `256`).
- Uses tokenizer's actual `pad_token_id` (`0`).
- Pads `attention_mask` with `0` and `token_type_ids` with `0`.
- Preserves `labels` as a 1D `torch.long` tensor of shape `(batch_size,)`.
- Optional `padding_mode="max_length"` supported when fixed shapes are explicitly needed.

## 5. DataLoader Factory (`src/models/bert/data_loader.py`)

`create_bert_dataloaders(...)` reads `experiments/configs/default.yaml`, loads `train.parquet` and `validation.parquet` via `load_cleaned_parquet()`, constructs both datasets and the collator, and returns `(train_loader, val_loader, metadata)`:

| Setting | Training DataLoader | Validation DataLoader |
| --- | --- | --- |
| `batch_size` | `16` | `16` |
| `shuffle` | `True` (seeded `torch.Generator(42)`) | `False` |
| `drop_last` | `False` | `False` |
| `num_workers` | `0` (Apple Silicon safe) | `0` |
| `padding_mode` | `dynamic` | `dynamic` |

## 6. Device Compatibility

- Active device detected via `get_device()`: **`mps`** (Apple Silicon `arm64`, Apple M4).
- Datasets stay in CPU memory; individual batches are moved to `mps` (or `cpu`) on demand via `move_batch_to_device(batch, device)`.
- Verified transferring the first training batch to `mps` cleanly (`['mps', 'mps', 'mps', 'mps']`).
- No CUDA assumptions anywhere in the code.

## 7. Actual Dataset & Batch Statistics (Train & Validation Only)

| Metric | Training (`train.parquet`) | Validation (`validation.parquet`) |
| --- | ---: | ---: |
| Dataset size | **`19,823`** | **`4,956`** |
| Number of batches (`batch_size=16`) | **`1,239`** | **`310`** |
| Final partial batch size (`drop_last=False`) | **`15`** (`19823 % 16`) | **`12`** (`4956 % 16`) |
| Observed max sequence length | **`256`** | **`256`** |

### First Training Batch (`shuffle=True, seed=42`)
- `input_ids`: `shape=(16, 256)`, `dtype=torch.int64`
- `attention_mask`: `shape=(16, 256)`, `dtype=torch.int64`
- `token_type_ids`: `shape=(16, 256)`, `dtype=torch.int64`
- `labels`: `shape=(16,)`, `dtype=torch.int64` — `[1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 1, 0]`
- Active (non-padded) lengths: `[159, 256, 256, 137, 224, 256, 182, 60, 159, 256, 188, 161, 242, 256, 167, 133]`

### First Validation Batch (`shuffle=False`)
- `input_ids`, `attention_mask`, `token_type_ids`: `shape=(16, 256)`, `dtype=torch.int64`
- `labels`: `shape=(16,)`, `dtype=torch.int64` — `[0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 0, 0, 1]`
- Active (non-padded) lengths: `[168, 256, 224, 249, 256, 100, 194, 164, 256, 256, 167, 256, 256, 178, 196, 176]`

All batches were iterated to verify `seq_len <= 256`, `attention_mask` strictly in `{0, 1}`, and `labels` strictly in `{0, 1}`.

## 8. Files Created / Modified

- Created: `src/models/bert/dataset.py`
- Created: `src/models/bert/data_loader.py`
- Modified: `src/models/bert/__init__.py` (added lazy exports)
- Created: `tests/test_bert_dataset.py` (`6` tests)
- Created: `tests/test_bert_dataloader.py` (`2` tests)
- Created: `reports/PHASE5_STEP5.4_DATASET_ENCODING_DATALOADERS_REPORT.md` (this report)

## 9. Test Results

- **Command:** `python -m pytest -v`
- **Result:** **`105 passed in 11.70s`** (`8` new dataset/DataLoader tests + `97` existing; `0` failed, **`0` warnings**).

## 10. Known Limitations & Preparation for Step 5.5

- Because `~41.2%` of reviews exceed `256` tokens, almost every batch of `16` reviews contains at least one review truncated to `256` tokens — so dynamic batch length frequently reaches `256` under random shuffling. (Length-grouped bucketing could further reduce padding waste if needed later.)
- No BERT model weights were downloaded, no forward pass was executed, no training loop was created, and neither test dataset was accessed. Stopped before **Step 5.5**.
