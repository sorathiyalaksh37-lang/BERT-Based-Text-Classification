# Phase 8 – Calibration and Threshold Methodology

## 1. What Model Calibration Means

A classifier is **well-calibrated** when its predicted probability reflects the true empirical likelihood of correctness. For example, among all predictions made with `0.85` confidence, approximately `85%` should be correct.

- **Expected Calibration Error (ECE)** partitions `[0, 1]` into $B = 15$ equal-width bins and computes the sample-weighted average gap between bin accuracy and bin confidence:
  $$\text{ECE} = \sum_{b=1}^{B} \frac{|B_b|}{N} \left| \text{acc}(B_b) - \text{conf}(B_b) \right|$$
- **Brier Score** and **Log Loss (NLL)** measure proper scoring error across all predicted probabilities.

---

## 2. Why Fine-Tuned BERT Can Be Overconfident

Deep neural networks with high capacity (like `bert-base-uncased`) trained with cross-entropy loss can continue increasing logit magnitudes even after reaching near-zero training error. Because softmax exponentiates logits, large logit margins push probabilities toward `0.99+` even on ambiguous or misclassified reviews. On our IMDb validation set (`4,956` samples), baseline BERT had `0.987631` mean confidence despite `0.914245` accuracy, causing `359` errors with `>= 0.90` confidence.

---

## 3. What Temperature Scaling Does

**Temperature scaling** is a single-parameter post-hoc calibration method that divides raw logits $\mathbf{z} = [z_0, z_1]$ by a learned positive scalar $T > 0$ before applying softmax:
$$\hat{\mathbf{p}}_{\text{cal}} = \text{softmax}\left(\frac{\mathbf{z}}{T}\right)$$

---

## 4. How Temperature Is Learned Using Validation Logits

1. Extract raw `(4956, 2)` logits $\mathbf{z}$ from the frozen BERT checkpoint on the validation set.
2. Parameterize $T = \exp(\tau) > 0$ so $T$ remains strictly positive.
3. Minimize validation Negative Log-Likelihood (cross-entropy) with respect to $\tau$ using deterministic PyTorch L-BFGS (`strong_wolfe` line search):
   $$\mathcal{L}(T) = -\frac{1}{N} \sum_{i=1}^{N} \log \left( \text{softmax}\left(\frac{\mathbf{z}_i}{T}\right)_{y_i} \right)$$
4. On our validation set, this yielded **`T = 2.1930951897198234`** (`NLL`: `0.376055` → `0.245389`).

---

## 5. Why Dividing Logits by $T > 1$ Softens Probabilities

When $T > 1$, the scaled logit gap $(z_1 - z_0) / T$ shrinks toward `0`, reducing extreme softmax saturation while **strictly preserving the ordering** of the two logits (and therefore preserving `argmax`, ROC-AUC, and PR-AUC).

---

## 6. Classification Threshold & Why Default Is `0.50`

For binary classification, a **decision threshold** $\theta \in [0, 1]$ converts a continuous positive-class probability $p_1$ into a discrete label:
$$\hat{y} = \begin{cases} 1 \text{ (POSITIVE)} & \text{if } p_1 \ge \theta \\ 0 \text{ (NEGATIVE)} & \text{otherwise} \end{cases}$$

The default threshold is **`0.50`** because in binary softmax ($p_0 + p_1 = 1$), $p_1 \ge 0.50$ is equivalent to $\arg\max_c p_c$ (assuming symmetric misclassification costs and balanced classes).

---

## 7. Why `0.43` Was Selected

Sweeping $\theta \in [0.10, 0.90]$ in `0.01` increments on calibrated validation probabilities showed that **`0.43`** maximized validation F1-score (`0.917195` vs. `0.915423` at `0.50`), reducing false negatives from `189` to `174` while increasing recall (`0.924066` → `0.930092`) with a small precision trade-off (`0.906940` → `0.904650`).

---

## 8. Calibration vs. Threshold Optimization

| Aspect | Temperature Scaling | Threshold Optimization |
|---|---|---|
| Operates on | Raw logits $\mathbf{z} \mapsto \mathbf{z}/T$ | Calibrated probability $p_1 \ge \theta$ |
| Changes probabilities? | **Yes** (ECE, Brier, Log Loss) | **No** |
| Changes `argmax` / ROC-AUC? | **No** (monotonic) | Threshold changes discrete predictions, not ROC-AUC |
| Goal | Accurate probability estimates | Optimal precision/recall/F1 trade-off |

Changing the decision threshold does **not** alter probability calibration metrics (ECE, MCE, Brier score, Log Loss), because those metrics evaluate the continuous probability outputs $\hat{\mathbf{p}}$ rather than the thresholded discrete labels.

---

## 9. Inference Output Terms Explained

- **`negative_probability` ($p_0$)**: Calibrated (or baseline) probability of class `0` (`NEGATIVE`), with $p_0 + p_1 = 1$.
- **`positive_probability` ($p_1$)**: Calibrated (or baseline) probability of class `1` (`POSITIVE`).
- **`applied_threshold` ($\theta$)**: Decision cutoff applied to `positive_probability` (`0.50` baseline, `0.43` calibrated).
- **`label` / `sentiment` (Predicted Class)**: `1` (`"POSITIVE"`) if `positive_probability >= applied_threshold`, else `0` (`"NEGATIVE"`).
- **`confidence`**: The probability of the **predicted class** (`positive_probability` if `label == 1`, else `negative_probability`). Note: when $\theta = 0.43$ and $p_1 \in [0.43, 0.50)$, the predicted class is `POSITIVE` and `confidence` equals $p_1$ (even though $p_0 > 0.50$).
