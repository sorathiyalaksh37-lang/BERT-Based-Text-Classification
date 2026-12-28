# Phase 8 – Step 8.4: Calibration Evaluation Report

## 1. Evaluation Methodology
- **Dataset**: IMDb validation split (`4,956` samples; official test set untouched).
- **Baseline model**: Fine-tuned `bert-base-uncased` (Epoch 3 checkpoint, `T = 1.0`).
- **Calibrated model**: Post-hoc temperature scaling (`T = 2.193095`) applied to raw validation logits without modifying model weights or refitting `T`.
- **Calibration binning**: 15 equal-width bins over `[0.0, 1.0]` using max-class predicted probability and prediction correctness.

## 2. Baseline vs. Calibrated Metrics

| Metric | Baseline | Temperature-Scaled | Delta |
|---|---:|---:|---:|
| ECE (15 bins) | 0.075429 | 0.052465 | -0.022964 |
| MCE (15 bins) | 0.401769 | 0.228342 | -0.173427 |
| Brier Score | 0.079007 | 0.069166 | -0.009842 |
| Log Loss / NLL | 0.376055 | 0.245389 | -0.130665 |
| Accuracy | 0.914245 | 0.914245 | +0.000000 |
| Precision | 0.906940 | 0.906940 | +0.000000 |
| Recall | 0.924066 | 0.924066 | +0.000000 |
| F1-score | 0.915423 | 0.915423 | +0.000000 |
| ROC-AUC | 0.971531 | 0.971531 | +0.000000 |
| PR-AUC | 0.971285 | 0.971286 | +0.000000 |

- **Confusion matrix (unchanged)**: `[[2231, 236], [189, 2300]]`
- **Predicted classes unchanged**: `True`
- **Classification metrics unchanged**: `True`

## 3. Confidence & High-Confidence Error Analysis
- **Overall mean confidence**: `0.987631` → `0.925631` (`-0.062000`)
- **Correct predictions mean confidence** (`n=4,531`): `0.991506` → `0.933031`
- **Incorrect predictions mean confidence** (`n=425`): `0.946318` → `0.846737`

### High-Confidence Incorrect Predictions

| Confidence Threshold | Baseline Errors | Calibrated Errors | Reduction |
|---|---:|---:|---:|
| `>= 0.90` | 359 | 204 | -155 |
| `>= 0.95` | 314 | 14 | -300 |
| `>= 0.99` | 219 | 0 | -219 |

### Confidence by Predicted Class
- **Predicted Negative (`0`) mean confidence**: `0.987926` → `0.925578`
- **Predicted Positive (`1`) mean confidence**: `0.987349` → `0.925682`

### Calibration Bin Population
- **Baseline**: `7` empty bins (`[0, 1, 2, 3, 4, 5, 6]`), `5` low-population bins (`< 30` samples: `[7, 8, 9, 10, 11]`).
- **Calibrated**: `7` empty bins (`[0, 1, 2, 3, 4, 5, 6]`), `1` low-population bins (`< 30` samples: `[7]`).

## 4. Interpretation & Conclusions
- **Did calibration improve?** Yes. Temperature scaling reduced ECE (`0.0754` → `0.0525`), Brier score (`0.0790` → `0.0692`), and Log Loss / NLL (`0.3761` → `0.2454`), while substantially reducing overconfident errors at `>= 0.95` and `>= 0.99`.
- **Did classification performance remain unchanged?** Yes. Because positive scalar temperature scaling is strictly monotonic on logits, `argmax` predictions, confusion matrix, accuracy (`0.9142`), and F1 (`0.9154`) remain identical.
- **Charts saved under**: `/Users/lakshsorathiya/BERT-Based-Text-Classification/bert-text-classification/reports/figures/phase8/step8_4_calibration_evaluation` (`01_reliability_comparison.png` through `06_confidence_bins_comparison.png`).

## 5. Limitations
- Evaluation is performed on the `4,956`-sample IMDb validation split; `T` was also fit on this validation split, so final unbiased calibration generalization should be checked on the held-out test set only when approved.
- Several mid-confidence bins remain empty or sparsely populated because BERT outputs are heavily concentrated near `0.90–1.00` even after scaling.
