# Phase 8 – Step 8.6: Three-Configuration Validation Comparison Report

## 1. Methodology
- **Dataset**: IMDb validation split (`4,956` samples in original order; official test set untouched).
- **Distinction between calibration and classification**: Probability calibration metrics (ECE, MCE, Brier score, Log Loss, ROC-AUC, PR-AUC) are computed from continuous probabilities; classification metrics (Accuracy, Precision, Recall, F1, Specificity, FPR, FNR, Confusion Matrix) depend on the decision threshold.

## 2. The Three Configurations
- **Configuration A – Original BERT**: Baseline probabilities (`T = 1.0`), decision threshold `0.50`.
- **Configuration B – Temperature-Scaled BERT**: Calibrated probabilities (`T = 2.1930951897198234`), decision threshold `0.50`.
- **Configuration C – Temperature-Scaled + Optimized Threshold**: Calibrated probabilities (`T = 2.1930951897198234`), decision threshold `0.43`.

## 3. Classification Performance Comparison (Validation)

| Metric | Config A (`T=1.0, 0.50`) | Config B (`T=2.19, 0.50`) | Config C (`T=2.19, 0.43`) |
|---|---:|---:|---:|
| Accuracy | 0.914245 | 0.914245 | 0.915658 |
| Precision | 0.906940 | 0.906940 | 0.904650 |
| Recall | 0.924066 | 0.924066 | 0.930092 |
| F1-score | 0.915423 | 0.915423 | 0.917195 |
| Specificity | 0.904337 | 0.904337 | 0.901094 |
| FPR | 0.095663 | 0.095663 | 0.098906 |
| FNR | 0.075934 | 0.075934 | 0.069908 |
| FP count | 236 | 236 | 244 |
| FN count | 189 | 189 | 174 |

## 4. Probability Calibration Comparison (Validation)

| Metric | Config A (`T=1.0`) | Config B (`T=2.19`) | Config C (`T=2.19`) |
|---|---:|---:|---:|
| ROC-AUC | 0.971531 | 0.971531 | 0.971531 |
| PR-AUC | 0.971285 | 0.971286 | 0.971286 |
| ECE (15 bins) | 0.075429 | 0.052465 | 0.052465 |
| MCE (15 bins) | 0.401769 | 0.228342 | 0.228342 |
| Brier Score | 0.079007 | 0.069166 | 0.069166 |
| Log Loss / NLL | 0.376055 | 0.245389 | 0.245389 |
| Mean Confidence | 0.987631 | 0.925631 | 0.925631 |

## 5. Confusion Matrix & Precision–Recall Trade-Offs
- **Config A**: `[[2231, 236], [189, 2300]]`
- **Config B**: `[[2231, 236], [189, 2300]]` (identical to Config A because positive scalar temperature scaling preserves `argmax`)
- **Config C**: `[[2223, 244], [174, 2315]]` (`-15` FN and `+8` FP vs. Config A/B; higher recall `0.9301` vs. `0.9241` with slightly lower precision `0.9047` vs. `0.9069`)

## 6. Objective-Specific Summary
- **Best for classification metrics (Accuracy & F1 on validation)**: **Configuration C** (`Accuracy=0.915658`, `F1=0.917195`), at the cost of a small precision decrease (`-0.002290`). If higher precision (`0.906940`) is preferred over recall, Config A/B at `0.50` achieve higher precision.
- **Best for probability calibration**: **Configurations B and C** (both use `T=2.193095`, achieving identical `ECE=0.052465`, `MCE=0.228342`, `Brier=0.069166`, and `Log Loss=0.245389` vs. Config A's `ECE=0.075429`, `Brier=0.079007`, `Log Loss=0.376055`). Threshold tuning does not alter probability calibration.

## 7. Limitations
- All comparisons are strictly on the `4,956`-sample IMDb validation split. Both `T` and threshold `0.43` were selected on this split; generalization must be verified on the held-out official test set in the final evaluation step.
- Charts saved under `/Users/lakshsorathiya/BERT-Based-Text-Classification/bert-text-classification/reports/figures/phase8/step8_6_model_comparison`.
