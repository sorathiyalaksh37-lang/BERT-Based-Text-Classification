# Phase 5 – Step 5.1: BERT Architecture and Configuration Report

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Model Identifier:** `bert-base-uncased`  
**Status:** **COMPLETE** (Config JSON inspected via `AutoConfig` only — **no** model weights downloaded, **no** training performed)

## 1. Environment & Dependency Versions

| Component | Version / Status |
| --- | --- |
| Python | `3.11.15` |
| PyTorch | `2.16.0` |
| Transformers | `4.57.6` |
| Tokenizers | `0.22.2` |
| NumPy | `1.26.4` |
| Active Computation Device | `mps` (Apple Silicon `arm64`, Apple M4) |
| MPS Built / Available | `True` / `True` |
| CUDA Available | `False` |

## 2. Actual Loaded `AutoConfig` Values (`bert-base-uncased`)

Loaded via `AutoConfig.from_pretrained("bert-base-uncased")` (lightweight JSON metadata only):

| Property | Expected (BERT-base) | Actual Loaded Value | Match? |
| --- | --- | --- | --- |
| `architectures` | `BertForMaskedLM` (pretrained base) | `['BertForMaskedLM']` | Yes |
| `model_type` | `bert` | `bert` | Yes |
| `num_hidden_layers` | `12` | `12` | Yes |
| `num_attention_heads` | `12` | `12` | Yes |
| `hidden_size` | `768` | `768` | Yes |
| `intermediate_size` | `3072` | `3072` | Yes |
| `vocab_size` | `30522` | `30522` | Yes |
| `max_position_embeddings` | `512` | `512` | Yes |
| `type_vocab_size` | `2` | `2` | Yes |
| `hidden_act` | `gelu` | `gelu` | Yes |
| `hidden_dropout_prob` | `0.1` | `0.1` | Yes |
| `attention_probs_dropout_prob` | `0.1` | `0.1` | Yes |
| `layer_norm_eps` | `1e-12` | `1e-12` | Yes |

### Analytical Parameter Count Estimate (No Weights Instantiated)

| Component | Parameters |
| --- | ---: |
| Embeddings (token + position + segment + LayerNorm) | `23,837,184` |
| 12 Transformer Encoder Layers | `85,054,464` |
| Pooler (`768 × 768 + 768`) | `590,592` |
| **Total BERT-Base Encoder** | **`109,482,240`** |
| Binary Classification Head (`768 × 2 + 2`) | `1,538` |
| **Total for `BertForSequenceClassification` (`num_labels=2`)** | **`109,483,778`** |

## 3. Centralized Experiment Configuration (`experiments/configs/default.yaml`)

Initial `bert` settings (for later phases; not tuned or trained now):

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

## 4. Beginner-Friendly Guide to BERT Architecture

### 4.1 What is BERT?
**BERT** (*Bidirectional Encoder Representations from Transformers*) is a pretrained deep language model developed by Google. It is first trained on massive text corpora to understand general English grammar and meaning, then **fine-tuned** on a smaller task-specific dataset (like IMDb movie reviews).

### 4.2 Bidirectional Context
Older models read text strictly left-to-right or right-to-left. BERT reads the **entire sentence in both directions at once**, so every word's meaning is shaped by both the words before it and the words after it. For example, *"not"* influences *"good"* and *"wasted"* is understood differently in *"no wasted moments"*.

### 4.3 Transformer Encoder Architecture
BERT-base stacks **12 identical Transformer Encoder blocks**. Each block takes a sequence of `768`-dimensional token vectors, mixes context across all tokens using **multi-head self-attention**, refines each token independently using a **feed-forward network**, and applies residual connections and layer normalization (`LayerNorm`).

### 4.4 Self-Attention
Self-attention lets each token look at every other token in the review and ask: *"How relevant is that word to understanding me?"* It computes attention weights using **Query (`Q`)**, **Key (`K`)**, and **Value (`V`)** projections, producing a weighted summary of the whole sequence for every token.

### 4.5 Multi-Head Attention
Instead of doing one attention pass over `768` dimensions, BERT splits it into **12 parallel attention heads** of `64` dimensions each (`12 × 64 = 768`). Different heads can specialize in different relationships — such as negation links, subject-verb agreement, or adjective-noun sentiment pairs.

### 4.6 Feed-Forward Network (FFN)
After multi-head attention, each token vector passes through a two-layer neural network that expands from `768 → 3,072` dimensions, applies the smooth `GELU` activation, and projects back `3,072 → 768`. This adds non-linear capacity to capture complex semantic patterns.

### 4.7 Token, Position, and Segment Embeddings
Every input token starts as the sum of three learned `768`-dimensional vectors:
- **Token Embedding:** Maps each WordPiece subword ID (`0` to `30,521`) to its base meaning vector.
- **Position Embedding:** Encodes where the token sits in the review (index `0` to `511`), since attention itself has no built-in sense of word order.
- **Segment Embedding:** Distinguishes Sentence A (`0`) from Sentence B (`1`) for sentence-pair tasks (for single IMDb reviews, all tokens use segment `0`).

### 4.8 Special Tokens
- **`[CLS]`:** Placed at the very start of every input. Its final hidden representation summarizes the entire review and is fed into the classification head.
- **`[SEP]`:** Marks the end of a sequence (or separates two sentences).
- **`[PAD]`:** Filler token used to pad shorter reviews up to the batch's sequence length (ignored by attention masks).
- **`[MASK]`:** Used during BERT's pretraining (*Masked Language Modeling*) to hide random words so the model learns context; **not** used during sentiment classification inference.

### 4.9 How BERT Performs Binary Sentiment Classification
1. Tokenize a cleaned review and prepend `[CLS]`, append `[SEP]`, pad/truncate to `max_length` (initially `256`).
2. Pass `input_ids`, `attention_mask`, and `token_type_ids` through the 12 encoder layers.
3. Take the final `[CLS]` representation (`768` numbers) via the pooler layer.
4. Pass it through a small linear classification head (`768 → 2` logits) representing **Negative (`0`)** and **Positive (`1`)**.
5. During fine-tuning, apply Cross-Entropy loss and gently update weights (`learning_rate = 2e-5`) for a few epochs.

### 4.10 BERT vs. TF-IDF Traditional ML Models

| Aspect | Traditional ML (TF-IDF + LR / NB / SVM) | Fine-Tuned BERT (`bert-base-uncased`) |
| --- | --- | --- |
| Text Representation | Sparse word/bigram counts (`20,000` features) | Dense contextual vectors (`768`-dim per token) |
| Word Order & Context | Mostly ignored (only short n-grams) | Modeled deeply via bidirectional self-attention |
| Negation & Sarcasm | Often misled (e.g., *"no wasted moments"*) | Better captures long-range negation scope |
| Compute & Speed | Very fast (~4.5s train on CPU, ~0.11ms/review) | Heavy (~109.5M params; benefits from MPS/GPU) |
| Sequence Length Limit | Unlimited review length | Hard limit of **`512` WordPiece tokens** |

## 5. Files Created / Modified

- Created: `src/models/bert/__init__.py`
- Created: `src/models/bert/bert_config.py`
- Created: `tests/test_bert_config.py`
- Modified: `experiments/configs/default.yaml` (added centralized `bert` section)
- Created: `reports/PHASE5_STEP5.1_BERT_ARCHITECTURE_REPORT.md` (this report)

## 6. Test Results & Restrictions Check

- Full `python -m pytest -v` run: **see Step 5.1 completion summary below** (all existing 76 tests + 6 new BERT config tests = **`82`** total).
- Zero pretrained weights downloaded, zero training performed, zero test datasets accessed, and no Phase 3 / Phase 4 files modified. Stopped before **Step 5.2**.
