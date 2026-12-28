# Phase 8 – BERT Inference Usage Guide

## 1. Overview

`predict_bert_sentiment()` in [src/models/bert/predictor.py](file:///Users/lakshsorathiya/BERT-Based-Text-Classification/bert-text-classification/src/models/bert/predictor.py) provides both backward-compatible baseline inference and calibrated inference using the saved fine-tuned BERT checkpoint and Phase 8 calibration artifacts.

### Key Paths
- **Trained Checkpoint**: `models/bert/best_checkpoint/`
- **Temperature Scaler**: `experiments/bert/phase8_calibration/temperature_scaling/temperature_scaler.json` (`T = 2.1930951897198234`)
- **Selected Threshold**: `experiments/bert/phase8_calibration/threshold_optimization/selected_threshold.json` (`selected_threshold = 0.43`)

---

## 2. Function Signature & Parameters

```python
def predict_bert_sentiment(
    texts: Union[str, Sequence[str]],
    checkpoint_dir: Path | str = DEFAULT_BERT_CHECKPOINT_DIR,
    device: torch.device | str | None = None,
    apply_cleaning: bool = True,
    max_length: int = DEFAULT_MAX_SEQ_LENGTH,
    batch_size: int = 16,
    temperature: float | None = None,
    threshold: float | None = None,
    use_calibration: bool = False,
    scaler_path: Path | str = DEFAULT_TEMPERATURE_SCALER_PATH,
    threshold_path: Path | str = DEFAULT_SELECTED_THRESHOLD_PATH,
) -> list[dict[str, Any]]:
```

- `texts`: Single non-empty review string or non-empty sequence of review strings.
- `checkpoint_dir`: Path to checkpoint directory (defaults to `models/bert/best_checkpoint`).
- `device`: Target PyTorch device (`None` auto-selects `cuda` > `mps` > `cpu`).
- `apply_cleaning`: Applies `clean_text()` before tokenization when `True`.
- `max_length`: Max WordPiece length (`256` by default, up to `512`).
- `batch_size`: Batch size for tokenized inference (`16` by default).
- `use_calibration`: When `False` (default), uses `T=1.0`, `threshold=0.50` without loading JSON artifacts. When `True`, loads `temperature_scaler.json` and `selected_threshold.json` via `load_calibration_settings()`.
- `temperature` / `threshold`: Optional explicit overrides for `T > 0` and `threshold in [0, 1]`.

---

## 3. Return Dictionary Fields

Each item in the returned list contains:
- `label` (`int`): `0` (`NEGATIVE`) or `1` (`POSITIVE`), computed as `int(positive_probability >= applied_threshold)`.
- `sentiment` (`str`): `"NEGATIVE"` or `"POSITIVE"`.
- `negative_probability` (`float`): Softmax probability for class `0`.
- `positive_probability` (`float`): Softmax probability for class `1`.
- `confidence` (`float`): Probability of the **predicted class** (`positive_probability` if `label == 1`, else `negative_probability`).
- `logits` (`list[float]`): Raw unscaled `[negative_logit, positive_logit]`.
- `is_calibrated` (`bool`): Matches `use_calibration`.
- `temperature` (`float`): Temperature divisor applied once to `logits` before softmax.
- `applied_threshold` (`float`): Decision threshold applied to `positive_probability`.

---

## 4. Usage Examples

### Baseline Inference (`use_calibration=False`)

```python
from src.models.bert.predictor import predict_bert_sentiment

preds = predict_bert_sentiment(
    "The movie was fantastic. The acting was excellent, and I thoroughly enjoyed every minute.",
    use_calibration=False,
)
print(preds[0])
# {'label': 1, 'sentiment': 'POSITIVE', 'confidence': 0.998167..., 'is_calibrated': False, 'temperature': 1.0, 'applied_threshold': 0.5, ...}
```

### Calibrated Inference (`use_calibration=True`)

```python
from src.models.bert.predictor import predict_bert_sentiment

preds = predict_bert_sentiment(
    [
        "The movie was fantastic. The acting was excellent, and I thoroughly enjoyed every minute.",
        "The movie was terrible. The acting was poor, and I completely regret watching it.",
    ],
    use_calibration=True,
)
```

### Explicit Temperature & Threshold Override

```python
from src.models.bert.predictor import predict_bert_sentiment

preds = predict_bert_sentiment(
    "A decent film with mixed pacing.",
    use_calibration=True,
    temperature=2.0,
    threshold=0.50,
)
```

### Loading Calibration Settings Directly

```python
from src.models.bert.predictor import load_calibration_settings

temperature, threshold = load_calibration_settings()
# temperature=2.1930951897198234, threshold=0.43
```
