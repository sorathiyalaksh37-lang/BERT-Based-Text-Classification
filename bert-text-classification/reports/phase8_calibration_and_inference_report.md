# Phase 8 – Calibration and Inference Technical Report

**Project:** BERT-Based Intelligent Text Classification System  
**Phase:** Phase 8 – Confidence Calibration, Threshold Optimization, and Inference Integration  
**Status:** Completed (Validation-Only; Official Test Set Untouched)

---

## 1. Executive Summary

Phase 8 audited, calibrated, and integrated post-hoc confidence calibration into the fine-tuned `bert-base-uncased` binary sentiment classifier on the `4,956`-sample IMDb validation split (`data/processed/phase4/validation.parquet`), without retraining the model, modifying `models/bert/best_checkpoint/`, or accessing the official IMDb test set.

- **Temperature Scaling (`T = 2.1930951897198234`)** reduced 15-bin Expected Calibration Error (ECE) from `0.075429` to `0.052465` (`-0.022964`), Brier score from `0.079007` to `0.069166`, Log Loss / NLL from `0.376055` to `0.245389`, and high-confidence errors (`conf >= 0.95`) from `314` down to `14` (`0` errors at `>= 0.99`), while keeping classification accuracy (`0.914245`) and F1 (`0.915423`) unchanged.
- **Threshold Optimization (`0.43`)** on calibrated validation probabilities raised validation F1 from `0.915423` to `0.917195` and accuracy from `0.914245` to `0.915658`.
- **Calibrated Inference Integration** in `src/models/bert/predictor.py` preserves backward compatibility (`use_calibration=False` by default) while supporting `use_calibration=True` with `temperature_scaler.json` and `selected_threshold.json`.
- **Automated Testing**: Full suite passed (`153 passed, 0 failed, 0 skipped`).

---

## 2. Project Objective

Build a well-calibrated, production-ready sentiment inference pipeline that provides reliable probability estimates and calibrated binary predictions (`0 = NEGATIVE`, `1 = POSITIVE`) while preserving the trained `bert-base-uncased` checkpoint and strict validation/test separation.

---

## 3. BERT Model Architecture

- **Pretrained Backbone**: `bert-base-uncased` (`BertForSequenceClassification`)
- **Task**: Binary sentiment classification (`num_labels = 2`)
- **Label Mapping**: `0 = NEGATIVE`, `1 = POSITIVE` (`id2label = {"0": "NEGATIVE", "1": "POSITIVE"}`)
- **Checkpoint**: `models/bert/best_checkpoint/` (`model.safetensors`, `437,958,648` bytes; `hidden_size = 768`, `num_hidden_layers = 12`, `num_attention_heads = 12`, `intermediate_size = 3072`, `vocab_size = 30522`, `float32`).

---

## 4. Dataset and Training Configuration

- **Validation Dataset**: `data/processed/phase4/validation.parquet` (`4,956` samples: `2,467` negative, `2,489` positive; `310` batches at `batch_size = 16`, `max_length = 256`).
- **Training Summary (from `checkpoint_metadata.json`)**:
  - `best_epoch`: `3` (of `3` epochs)
  - `learning_rate`: `2e-5`, `effective_batch_size`: `16`
  - `selection_metric`: `val_f1` (`0.915423`)
- **Test Set Policy**: Official (`test_official_cleaned.parquet`) and overlap-free (`test_overlap_free_cleaned.parquet`) test sets were **not** accessed during Phase 8.

---

## 5. Baseline Model Evaluation

Evaluated on `4,956` validation samples (`models/bert/best_checkpoint/`, `T = 1.0`, `threshold = 0.50`, device `mps`):

| Metric | Value |
|---|---:|
| Accuracy | `0.914245` |
| Precision | `0.906940` |
| Recall | `0.924066` |
| F1-score | `0.915423` |
| ROC-AUC | `0.971531` |
| PR-AUC | `0.971285` |
| ECE (15 bins) | `0.075429` |
| MCE (15 bins) | `0.401769` |
| Brier Score | `0.079007` |
| Log Loss / NLL | `0.376055` |
| Confusion Matrix | `[[2231, 236], [189, 2300]]` |

---

## 6. Baseline Confidence Analysis

From `experiments/bert/phase8_calibration/baseline/baseline_confidence_analysis.json`:
- **Overall mean confidence**: `0.987631` (median `0.998273`, min `0.500485`, max `0.998949`)
- **Correct predictions (`n = 4,531`)**: mean confidence `0.991506`, median `0.998348`
- **Incorrect predictions (`n = 425`)**: mean confidence `0.946318`, median `0.991283`
- **High-confidence errors (`conf >= 0.90`)**: **`359`** (`84.47%` of all errors; `7.24%` of all validation samples)

---

## 7. Why Calibration Was Necessary

Although baseline BERT achieved strong discrimination (`ROC-AUC = 0.971531`, `F1 = 0.915423`), its softmax probabilities were heavily overconfident: `95.70%` (`4,743 / 4,956`) of predictions fell in the `[0.9333, 1.0000]` bin with mean confidence `0.996057` vs. empirical accuracy `0.930213`, producing `359` errors at `>= 0.90` confidence (`314` at `>= 0.95`, `219` at `>= 0.99`).

---

## 8. Temperature Scaling Methodology

`TemperatureScaler` (`src/evaluation/calibration.py`) learns a single scalar `T > 0` (parameterized in log-space as `T = exp(log_temp)`) on raw `(4956, 2)` validation logits by minimizing cross-entropy / negative log-likelihood (NLL) via deterministic PyTorch `LBFGS` (`strong_wolfe` line search, `max_iter=100`, `lr=0.05`). Model weights remain frozen, and calibrated probabilities are computed as `softmax(logits / T)`.

---

## 9. Learned Temperature

From `experiments/bert/phase8_calibration/temperature_scaling/temperature_scaler.json`:
- **Learned temperature**: **`T = 2.1930951897198234`** (`31` closure evaluations, `converged = true`)
- **NLL reduction**: `0.376055` → `0.245389` (`-0.130665`)

---

## 10. Calibration Evaluation

Comparison on all `4,956` aligned validation samples (`experiments/bert/phase8_calibration/evaluation/calibration_comparison.json`):

| Metric | Baseline (`T=1.0`) | Temperature-Scaled (`T=2.1931`) | Delta |
|---|---:|---:|---:|
| ECE (15 bins) | `0.075429` | `0.052465` | `-0.022964` |
| MCE (15 bins) | `0.401769` | `0.228342` | `-0.173427` |
| Brier Score | `0.079007` | `0.069166` | `-0.009842` |
| Log Loss / NLL | `0.376055` | `0.245389` | `-0.130665` |
| Overall Mean Confidence | `0.987631` | `0.925631` | `-0.062000` |
| Errors with `conf >= 0.90` | `359` | `204` | `-155` |
| Errors with `conf >= 0.95` | `314` | `14` | `-300` |
| Errors with `conf >= 0.99` | `219` | `0` | `-219` |
| Accuracy / F1 | `0.914245` / `0.915423` | `0.914245` / `0.915423` | `0.000000` |

---

## 11. Threshold Optimization

Threshold sweep from `0.10` to `0.90` (step `0.01`, `81` thresholds) on `calibrated_positive_probability` (`experiments/bert/phase8_calibration/threshold_optimization/selected_threshold.json`):
- **Selected threshold**: **`0.43`** (criterion: max validation F1, tie-break by higher precision then closeness to `0.50`).
- **Default (`0.50`) vs. Optimized (`0.43`)**:
  - Accuracy: `0.914245` → `0.915658` (`+0.001412`)
  - Precision: `0.906940` → `0.904650` (`-0.002290`)
  - Recall: `0.924066` → `0.930092` (`+0.006027`)
  - F1-score: `0.915423` → `0.917195` (`+0.001772`)
  - Confusion matrix: `[[2231, 236], [189, 2300]]` → `[[2223, 244], [174, 2315]]` (`-15` FN, `+8` FP)

---

## 12. Three-Configuration Comparison

From `experiments/bert/phase8_calibration/model_comparison/three_configuration_comparison.json`:

| Metric | Config A (`T=1.0, thr=0.50`) | Config B (`T=2.1931, thr=0.50`) | Config C (`T=2.1931, thr=0.43`) |
|---|---:|---:|---:|
| Accuracy | `0.914245` | `0.914245` | `0.915658` |
| Precision | `0.906940` | `0.906940` | `0.904650` |
| Recall | `0.924066` | `0.924066` | `0.930092` |
| F1-score | `0.915423` | `0.915423` | `0.917195` |
| ROC-AUC | `0.971531` | `0.971531` | `0.971531` |
| PR-AUC | `0.971285` | `0.971286` | `0.971286` |
| ECE (15 bins) | `0.075429` | `0.052465` | `0.052465` |
| Brier Score | `0.079007` | `0.069166` | `0.069166` |
| Log Loss / NLL | `0.376055` | `0.245389` | `0.245389` |

**Configuration C** achieved the highest validation F1-score (`0.917195`) and accuracy (`0.915658`) among the three configurations, while **Configurations B and C** tied for best probability calibration (`ECE = 0.052465`, `Brier = 0.069166`, `Log Loss = 0.245389`).

---

## 13. Calibrated Inference Implementation

`src/models/bert/predictor.py` provides:
- `load_calibration_settings(scaler_path=..., threshold_path=...)` — loads and validates `temperature` (`> 0`, finite) and `selected_threshold` (`[0, 1]`, finite).
- `predict_bert_sentiment(..., use_calibration=False, temperature=None, threshold=None, ...)` — preserves uncalibrated defaults (`T=1.0, thr=0.50`) when `use_calibration=False`, and applies `logits / T` once before softmax + `positive_probability >= applied_threshold` when `use_calibration=True`, returning predicted-class `confidence` and metadata (`is_calibrated`, `temperature`, `applied_threshold`).

---

## 14. Baseline vs. Calibrated Inference

- **Baseline (`use_calibration=False`)**: Does not touch calibration files, uses `T=1.0` and `threshold=0.50`.
- **Calibrated (`use_calibration=True`)**: Loads `T=2.1930951897198234` and `threshold=0.43` (with explicit overrides supported), softening overconfident probabilities and applying the `0.43` positive boundary.

---

## 15. Real Checkpoint Inference Verification

Verified on Apple Silicon `mps` using `models/bert/best_checkpoint/` (Step 8.7.3):
- **Positive example**: Baseline `POSITIVE` (`pos_prob = 0.9982`, `conf = 0.9982`) → Calibrated `POSITIVE` (`pos_prob = 0.9465`, `conf = 0.9465`).
- **Negative example**: Baseline `NEGATIVE` (`neg_prob = 0.9982`, `conf = 0.9982`) → Calibrated `NEGATIVE` (`neg_prob = 0.9473`, `conf = 0.9473`).
- All 7 checkpoint file SHA-256 hashes matched identically before and after inference.

---

## 16. Automated Testing Results

- **Predictor tests** (`tests/test_bert_predictor.py`): `25 passed in 4.00s` (`0` failed, `0` skipped).
- **Full suite** (`.venv/bin/python -m pytest -v`): **`153 passed in 15.68s`** (`0` failed, `0` skipped).

---

## 17. Limitations

- **Validation-only selection**: Both temperature `T = 2.1930951897198234` and threshold `0.43` were selected using the `4,956`-sample IMDb validation split. Independent test evaluation remains future work and must be run on the held-out official test set before claiming out-of-sample generalization.
- **Sparsely populated mid-confidence bins**: `7` of `15` ECE bins (`[0.0, 0.4667]`) are empty because binary max-class confidence is always `>= 0.50`.
- **Model loading per call**: `predict_bert_sentiment()` loads the checkpoint per invocation; production API/UI serving (Phase 9) should cache the loaded model and tokenizer at startup.

---

## 18. Future Improvements

- Evaluate `Config A`, `Config B`, and `Config C` once on the held-out official IMDb test set when approved.
- Cache the loaded `(model, tokenizer, temperature, threshold)` in a FastAPI / Streamlit serving wrapper (Phase 9).

---

## 19. Final Conclusion

Phase 8 successfully diagnosed and mitigated BERT probability overconfidence via temperature scaling (`ECE`: `0.075429` → `0.052465`, `Log Loss`: `0.376055` → `0.245389`), tuned the decision threshold to `0.43` (`F1`: `0.915423` → `0.917195`), integrated calibrated inference cleanly into `src/models/bert/predictor.py`, and verified everything with `153` passing tests and intact checkpoint SHA-256 hashes.
