# Phase 6 – Step 6.1: Pretrained BERT Model Initialization Report

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Pretrained Checkpoint:** `bert-base-uncased`  
**Model Class:** `BertForSequenceClassification` (`AutoModelForSequenceClassification`)  
**Status:** **COMPLETE** (`110/110` unit tests passed; 2-sample MPS forward-pass smoke test passed; **no training performed**; neither test dataset accessed)

---

## 1. Objective

Download and initialize pretrained `bert-base-uncased` weights with a binary sentiment classification head, verify exact parameter counts and device placement on Apple Silicon MPS, and confirm end-to-end compatibility with the Phase 5 DataLoader via a 2-sample no-grad forward-pass smoke test — without training, computing loss, or running optimizer updates.

## 2. Pretrained Checkpoint & Loading Process

- Loaded via `load_bert_classifier()` in `src/models/bert/model.py` using `AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", ...)`.
- Centralized settings read from `experiments/configs/default.yaml`: `model_name="bert-base-uncased"`, `num_labels=2`, `random_seed=42`.
- Explicit label mappings attached to `model.config`:
  - `id2label = {0: "NEGATIVE", 1: "POSITIVE"}`
  - `label2id = {"NEGATIVE": 0, "POSITIVE": 1}`
- `set_seed(42)` is invoked immediately before loading so the newly initialized classification head weights (`classifier.weight`, `classifier.bias`) are reproducible.
- `AutoModelForMaskedLM` is **not** used.

> **Beginner-Friendly Note:** Loading a pretrained model reuses the language knowledge BERT already learned from reading billions of words (grammar, context, negation, vocabulary). The small binary **classification head** (`768 → 2`) is brand new and randomly initialized because pretraining did not know about IMDb sentiment labels (`0`/`1`). That is why Hugging Face logs a normal informational message advising that the head needs fine-tuning on our downstream task.

## 3. Model Architecture

| Property | Value |
| --- | --- |
| `model_class` | `BertForSequenceClassification` |
| `model_type` | `bert` |
| `num_hidden_layers` | `12` |
| `num_attention_heads` | `12` |
| `hidden_size` | `768` |
| `intermediate_size` | `3,072` |
| `vocab_size` | `30,522` |
| `max_position_embeddings` | `512` |
| `num_labels` | `2` |
| Data type (`dtype`) | `torch.float32` |
| Device | **`mps:0`** |

**Classification flow:** `[CLS]` token representation (`768`-dim) → Pooler → Dropout (`0.1`) → Linear classification layer (`768 → 2`) → 2 output logits (`NEGATIVE`, `POSITIVE`). All parameters remain **trainable** (`requires_grad=True`).

## 4. Parameter Count Audit

| Component | Actual Count | Matches Step 5.1 Estimate? |
| --- | ---: | --- |
| Pretrained BERT Encoder + Pooler | **`109,482,240`** | Exact match (`109,482,240`) |
| Newly Initialized Classification Head (`768 × 2 + 2`) | **`1,538`** | Exact match (`1,538`) |
| **Total Parameters** | **`109,483,778`** | Exact match (`109,483,778`) |
| **Trainable Parameters** | **`109,483,778`** (`100%`) | Exact match |
| **Non-Trainable Parameters** | **`0`** | Exact match |

## 5. Forward-Pass Smoke Test (2 Training Samples Only)

Executed via `run_forward_smoke_test()` using `torch.inference_mode()` with the model in `eval()` mode — **no loss computed, no backward pass, no optimizer updates**:

| Property | Value |
| --- | --- |
| Input tensor shape (`input_ids`) | `(2, 256)` |
| Output `logits` shape | **`(2, 2)`** |
| Output `logits` device | **`mps:0`** |
| Output `logits` dtype | `torch.float32` |
| All logits finite? | **`True`** |
| Sample logits (untrained head) | `[[0.2536, 0.5261], [0.3162, 0.4827]]` |
| Eval mode during smoke test | `True` |
| Final model mode restored | `train()` (`True`) |

## 6. Files Created / Modified

| Action | Path | Purpose |
| --- | --- | --- |
| Created | `src/models/bert/model.py` | `load_bert_classifier()`, `count_parameters()`, `get_model_summary()`, `run_forward_smoke_test()` |
| Modified | `src/models/bert/__init__.py` | Added lazy exports for model initialization utilities |
| Created | `tests/test_bert_model.py` | `5` lightweight unit tests using a tiny local `BertConfig` |
| Created | `reports/PHASE6_STEP6.1_BERT_MODEL_INITIALIZATION_REPORT.md` | This report |

## 7. Test Results

- **Command:** `python -m pytest -v`
- **Result:** **`110 passed in 12.19s`** (`5` new BERT model tests + `105` existing; `0` failed, **`0` warnings**).

## 8. Warnings & Issues

- Expected Hugging Face informational message on load: *`Some weights of BertForSequenceClassification were not initialized from the model checkpoint at bert-base-uncased and are newly initialized: ['classifier.bias', 'classifier.weight']`*. This is completely expected when attaching a new binary classification head.
- No errors or unexpected warnings.

## 9. Restrictions Verified & Preparation for Step 6.2

- Neither `test_official_cleaned.parquet` nor `test_overlap_free_cleaned.parquet` was accessed.
- No training, loss computation, backpropagation, or optimizer updates occurred.
- Existing Phase 3/4 datasets, Phase 4 splits, and `max_length=256` remain unchanged.
- Ready for **Step 6.2** (training loop / fine-tuning setup) upon review and approval.
