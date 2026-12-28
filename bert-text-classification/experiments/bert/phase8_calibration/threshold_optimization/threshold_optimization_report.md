# Phase 8 – Step 8.5: Threshold Optimization Report

## 1. Methodology
- **Dataset**: Temperature-scaled IMDb validation predictions (`4,956` samples; official test set untouched).
- **Decision rule**: `predicted_sentiment = 1 if calibrated_positive_probability >= threshold else 0`.
- **Sweep grid**: `0.10` to `0.90` inclusive, step `0.01` (`81` thresholds).
- **Selection criterion**: Maximum validation F1-score; tie-breakers: (1) higher precision, (2) closest to `0.50`.

## 2. Default vs. F1-Optimal Threshold Comparison

| Metric | Default (`0.50`) | F1-Optimal (`0.43`) | Delta |
|---|---:|---:|---:|
| Accuracy | 0.914245 | 0.915658 | +0.001412 |
| Precision | 0.906940 | 0.904650 | -0.002290 |
| Recall | 0.924066 | 0.930092 | +0.006027 |
| F1-score | 0.915423 | 0.917195 | +0.001772 |
| Specificity | 0.904337 | 0.901094 | -0.003243 |
| FPR | 0.095663 | 0.098906 | +0.003243 |
| FNR | 0.075934 | 0.069908 | -0.006027 |

## 3. Confusion Matrix Comparison
- **Default (`0.50`)**: `TN=2231, FP=236, FN=189, TP=2300`
- **F1-Optimal (`0.43`)**: `TN=2223, FP=244, FN=174, TP=2315`

## 4. Precision–Recall Trade-Off & Constraint Regions
- **Thresholds achieving `precision >= 0.90`**: `0.35` to `0.90` (56 thresholds)
- **Thresholds achieving `recall >= 0.90`**: `0.10` to `0.75` (66 thresholds)
- **Reason for selecting `0.43`**: Achieved the highest validation F1-score (`0.917195`) across `[0.10, 0.90]` under the defined tie-breaking rules.

## 5. Limitations & Validation-Only Status
- This threshold was selected solely on the `4,956`-sample IMDb validation split. Generalization of the selected threshold cannot be claimed until evaluated independently on the held-out test set in a later approved step.
- Charts saved under `/Users/lakshsorathiya/BERT-Based-Text-Classification/bert-text-classification/reports/figures/phase8/step8_5_threshold_optimization`.
