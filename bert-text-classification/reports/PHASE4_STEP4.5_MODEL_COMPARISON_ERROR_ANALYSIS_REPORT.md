# Phase 4 – Step 4.5: Traditional ML Model Comparison & Error Analysis Report

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Evaluation Scope:** **Validation data only** (`data/processed/phase4/validation.parquet`, `n = 4,956`). Neither test dataset was accessed.  
**Status:** **COMPLETE** (`70/70` unit tests passed; 10 visualizations generated; no models retrained)

## 1. Methodology

Loaded all three persisted artifacts (`logistic_regression_tfidf.joblib`, `naive_bayes_tfidf.joblib`, `linear_svm_tfidf.joblib`) and their metadata JSONs without retraining or refitting any vectorizer. Generated fresh predictions on `validation.parquet` (`2,489` positive, `2,467` negative) using probability scores for Logistic Regression / Naive Bayes and `decision_function()` margins for Linear SVM (`pos_label = 1`).

## 2. Unified Validation Comparison Table

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | TP | TN | FP | FN | Errors | Train (s) | Val Inf (s) | Avg Latency (ms) | Features |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression** | **`0.8923`** | `0.8853` | **`0.9024`** | **`0.8938`** | `0.9580` | `2,246` | `2,176` | `291` | `243` | **`534`** | `4.5825` | `0.5496` | `0.1109` | `20,000` |
| **Linear SVM** | `0.8906` | **`0.8868`** | `0.8967` | `0.8917` | **`0.9581`** | `2,232` | `2,182` | `285` | `257` | `542` | **`4.5448`** | **`0.5390`** | **`0.1087`** | `20,000` |
| **Multinomial NB** | `0.8692` | `0.8686` | `0.8714` | `0.8700` | `0.9419` | `2,169` | `2,139` | `328` | `320` | `648` | `4.5797` | `0.5472` | `0.1104` | `20,000` |

Saved as: `experiments/traditional/traditional_ml_comparison.csv` and `experiments/traditional/traditional_ml_comparison.json`.

### Model Ranking by Metric
- **Accuracy:** Logistic Regression (`0.8923`) > Linear SVM (`0.8906`) > Multinomial NB (`0.8692`)
- **Precision:** Linear SVM (`0.8868`) > Logistic Regression (`0.8853`) > Multinomial NB (`0.8686`)
- **Recall:** Logistic Regression (`0.9024`) > Linear SVM (`0.8967`) > Multinomial NB (`0.8714`)
- **F1-score:** Logistic Regression (`0.8938`) > Linear SVM (`0.8917`) > Multinomial NB (`0.8700`)
- **ROC-AUC:** Linear SVM (`0.9581`) ≈ Logistic Regression (`0.9580`) > Multinomial NB (`0.9419`)
- **Inference Latency:** Linear SVM (`0.1087 ms`) ≈ Multinomial NB (`0.1104 ms`) ≈ Logistic Regression (`0.1109 ms`)

## 3. Error Analysis (`experiments/traditional/validation_error_analysis.parquet`)

### Shared vs. Individual Errors (`n = 4,956`)

| Category | Validation Reviews | % of Validation Set |
| --- | ---: | ---: |
| All 3 models **correct** | **`4,101`** | `82.75%` |
| Exactly **1 model wrong** | `331` | `6.68%` |
| Exactly **2 models wrong** | `179` | `3.61%` |
| All **3 models wrong** | **`345`** | `6.96%` |

*(Per-model total errors: Logistic Regression `534`, Linear SVM `542`, Multinomial NB `648`.)*

### Uncertainty & High-Confidence Errors

*(Model score scales are **not** directly calibrated or interchangeable across model families.)*
- **Near decision boundary:**
  - Logistic Regression (`0.45 ≤ P ≤ 0.55`): `252` reviews
  - Multinomial NB (`0.45 ≤ P ≤ 0.55`): `346` reviews
  - Linear SVM (`|margin| ≤ 0.10`): `222` reviews
- **High-confidence incorrect predictions:**
  - Logistic Regression (`P ≥ 0.90` or `P ≤ 0.10`, wrong): `12` reviews
  - Multinomial NB (`P ≥ 0.90` or `P ≤ 0.10`, wrong): `13` reviews
  - Linear SVM (`|margin| ≥ 1.0`, wrong): `34` reviews

### Representative Difficult Examples (All 3 Models Incorrect)
1. **Negation / contrast (`train/pos/2469_10.txt`, actual=`1`, 17 words):** *"This is the definitive movie version of Hamlet. Branagh cuts nothing, but there are no wasted moments."* — LR `P=0.15`, NB `P=0.39`, SVM `margin=-0.98`. Negation words (*nothing*, *no*, *wasted*) misled bag-of-n-grams models despite positive meaning.
2. **Mixed sentiment (`train/neg/4400_4.txt`, actual=`0`, 71 words):** *"One of Frances Farmer's earliest movies; at 22, she is absolutely beautiful. Bing Crosby is in great voice, but the songs are not his best..."* — LR `P=0.88`, NB `P=0.82`, SVM `margin=+0.72`. Praise words outweighed the concluding negative critique.
3. **Very short / implicit reference (`train/neg/266_3.txt`, actual=`0`, 11 words):** *"You'd better choose Paul Verhoeven's even if you have watched it."* — LR `P=0.65`, NB `P=0.64`, SVM `margin=+0.58`.
4. **High-confidence LR error (`train/neg/11755_3.txt`, actual=`0`, LR `P=0.994`):** Opens with *"this is a great movie. I love the series on tv and so I loved the movie..."* — likely either mislabeled in IMDb or sarcastic/contrastive later in the review.
5. **Long review (`train/neg/4949_3.txt`, actual=`0`, 960 words):** LR `P=0.78`, NB `P=0.84`, SVM `margin=+1.27`.

## 4. Statistical Comparison (McNemar's Paired Test)

- **Null Hypothesis ($H_0$):** Each pair of models has the same error rate on the validation set (`b` = Model A right / Model B wrong; `c` = Model A wrong / Model B right).
- **Method:** Continuity-corrected chi-squared test (df=1; all discordant counts ≥ 25) with **Holm-Bonferroni** correction across the 3 pairs.

| Pair (A vs. B) | A Right / B Wrong (`b`) | A Wrong / B Right (`c`) | $\chi^2$ Statistic | Raw p-value | Holm-Corrected p-value | Sig. ($\alpha=0.05$)? |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **LR vs. NB** | `231` | `117` | `36.6925` | `1.3831e-09` | **`4.1493e-09`** | **Yes** |
| **LR vs. SVM** | `109` | `101` | `0.2333` | `0.6291` | **`0.6291`** | **No** |
| **NB vs. SVM** | `178` | `284` | `23.8636` | `1.0341e-06` | **`2.0681e-06`** | **Yes** |

*Note:* Both Logistic Regression and Linear SVM significantly outperform Multinomial Naive Bayes. The difference between Logistic Regression and Linear SVM is **not** statistically significant (`p_holm = 0.6291`), meaning they perform equivalently on this validation split. Statistical significance also does not by itself imply practical significance.

## 5. Visualizations (`reports/figures/phase4/step4_5/`)

1. `01_accuracy_comparison.png`
2. `02_precision_recall_f1_comparison.png`
3. `03_roc_curves_combined.png`
4. `04_confusion_matrices_side_by_side.png`
5. `05_training_time_comparison.png`
6. `06_inference_latency_comparison.png`
7. `07_error_counts_fp_fn.png`
8. `08_shared_vs_individual_errors.png`
9. `09_confidence_correct_vs_incorrect.png`
10. `10_length_vs_error_rate.png`

## 6. Strengths, Weaknesses & Recommended Candidate

- **Logistic Regression (Recommended Baseline Candidate):** Highest accuracy (`0.8923`), highest F1 (`0.8938`), highest recall (`0.9024`), fewest total errors (`534`), tied-top ROC-AUC (`0.9580`), and naturally produces probabilistic outputs.
- **Linear SVM:** Tied statistically with LR (`p_holm = 0.6291`), marginally highest precision (`0.8868`) and ROC-AUC (`0.9581`), fastest latency (`0.1087 ms/review`), but outputs uncalibrated margins instead of probabilities.
- **Multinomial Naive Bayes:** Fast and simple, but conditional independence assumption leads to significantly weaker performance (`0.8692` accuracy, `648` errors).

## 7. Unit-Test Results & Limitations

- **Pytest command:** `python -m pytest -v`
- **Result:** **`70 passed in 4.32s`** (`5` new comparison/McNemar tests + `65` existing; `0` failures, `0` warnings).
- **Note:** During test authoring, `test_mcnemar_chi2_continuity_corrected` initially used `n_disc = 20` (below the exact-binomial threshold of `25`); updated to `n_disc = 30` and re-passed.
- **Scope:** All results are strictly on **validation data only** (`n = 4,956`). Neither test set was accessed. Stopped before **Step 4.6**.
