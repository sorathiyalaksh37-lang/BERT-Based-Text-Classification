"""Cached BERT sentiment inference service for FastAPI.

Loads the fine-tuned BERT checkpoint, tokenizer, and Phase 8 calibration
settings exactly once at startup and guards PyTorch forward passes with a
thread lock for single-worker MPS/CPU safety.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Optional, Sequence

import numpy as np
import torch

from app.backend.config import BackendSettings
from src.models.bert.checkpointing import load_best_checkpoint
from src.models.bert.predictor import LABEL_TO_TEXT, load_calibration_settings
from src.models.bert.tokenization import tokenize_batch
from src.preprocessing.text_cleaner import clean_text
from src.utils.reproducibility import get_device


class CachedBertSentimentService:
    """Thread-safe singleton service holding the loaded BERT model and calibration state."""

    def __init__(self, settings: BackendSettings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self.model: Any = None
        self.tokenizer: Any = None
        self.checkpoint_metadata: dict[str, Any] = {}
        self.device: torch.device = get_device()
        self.default_temperature: float = 1.0
        self.default_threshold: float = 0.50
        self.model_loaded: bool = False
        self.calibration_loaded: bool = False
        self.startup_duration_ms: Optional[float] = None
        self.validation_summary: Optional[dict[str, Any]] = None

    def startup(self) -> None:
        """Load model checkpoint, tokenizer, and calibration artifacts once."""
        if self.model_loaded:
            return

        t0 = time.perf_counter()
        model, tokenizer, meta = load_best_checkpoint(
            self.settings.checkpoint_dir,
            device=self.device,
        )
        model.eval()

        temp, thr = load_calibration_settings(
            scaler_path=self.settings.temperature_scaler_path,
            threshold_path=self.settings.selected_threshold_path,
        )

        validation_summary: Optional[dict[str, Any]] = None
        comp_path = self.settings.comparison_metrics_path
        if comp_path.is_file():
            raw_comp = json.loads(comp_path.read_text(encoding="utf-8"))
            validation_summary = {
                "samples_evaluated": raw_comp.get("samples_evaluated"),
                "validation_only": True,
                "configurations": raw_comp.get("summary_table"),
            }

        self.model = model
        self.tokenizer = tokenizer
        self.checkpoint_metadata = dict(meta)
        self.default_temperature = float(temp)
        self.default_threshold = float(thr)
        self.validation_summary = validation_summary
        self.model_loaded = True
        self.calibration_loaded = True
        self.startup_duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    def shutdown(self) -> None:
        """Release cached model references cleanly on shutdown."""
        with self._lock:
            self.model = None
            self.tokenizer = None
            self.model_loaded = False
            self.calibration_loaded = False

    def get_health(self) -> dict[str, Any]:
        """Return public health/readiness metadata (no internal paths)."""
        is_ready = bool(self.model_loaded and self.calibration_loaded)
        return {
            "status": "ok" if is_ready else "degraded",
            "model_loaded": bool(self.model_loaded),
            "calibration_loaded": bool(self.calibration_loaded),
            "device": str(self.device),
            "default_use_calibration": True,
        }

    def get_model_info(self) -> dict[str, Any]:
        """Return public model architecture, calibration, and validation summary."""
        if not self.model_loaded:
            raise RuntimeError("BERT sentiment model is not loaded.")

        return {
            "model_name": str(self.checkpoint_metadata.get("model_name", "bert-base-uncased")),
            "model_class": str(
                self.checkpoint_metadata.get("model_class", "BertForSequenceClassification")
            ),
            "best_epoch": self.checkpoint_metadata.get("best_epoch"),
            "max_seq_length": int(self.settings.max_seq_length),
            "num_labels": int(self.checkpoint_metadata.get("num_labels", 2)),
            "labels": {str(k): v for k, v in LABEL_TO_TEXT.items()},
            "calibration_enabled_by_default": True,
            "default_temperature": float(self.default_temperature),
            "default_threshold": float(self.default_threshold),
            "validation_summary": self.validation_summary,
        }

    def predict_batch(
        self,
        texts: Sequence[str],
        use_calibration: bool = True,
        apply_cleaning: bool = True,
        temperature: Optional[float] = None,
        threshold: Optional[float] = None,
    ) -> tuple[list[dict[str, Any]], float]:
        """Run locked, cached BERT inference on one or more review texts."""
        if not self.model_loaded or self.model is None or self.tokenizer is None:
            raise RuntimeError("BERT sentiment model is not loaded.")

        if use_calibration:
            eff_temp = float(temperature) if temperature is not None else self.default_temperature
            eff_thr = float(threshold) if threshold is not None else self.default_threshold
        else:
            eff_temp = float(temperature) if temperature is not None else 1.0
            eff_thr = float(threshold) if threshold is not None else 0.50

        if not np.isfinite(eff_temp) or eff_temp <= 0.0:
            raise ValueError(f"temperature must be finite and > 0, got {eff_temp}")
        if not np.isfinite(eff_thr) or not (0.0 <= eff_thr <= 1.0):
            raise ValueError(f"threshold must be finite and in [0.0, 1.0], got {eff_thr}")

        processed = [clean_text(t) if apply_cleaning else t for t in texts]
        chunk_size = int(self.settings.inference_chunk_size)

        t_start = time.perf_counter()
        results: list[dict[str, Any]] = []

        with self._lock, torch.inference_mode():
            for start in range(0, len(processed), chunk_size):
                chunk = processed[start : start + chunk_size]
                chunk_t0 = time.perf_counter()

                encoded = tokenize_batch(
                    chunk,
                    tokenizer=self.tokenizer,
                    max_length=self.settings.max_seq_length,
                    padding="dynamic",
                    validate=False,
                )
                inputs = {
                    k: torch.tensor(v, dtype=torch.long, device=self.device)
                    for k, v in encoded.items()
                }
                logits = self.model(**inputs).logits
                if not torch.isfinite(logits).all():
                    raise RuntimeError("Non-finite logits encountered during BERT inference.")
                probs = torch.softmax(logits / eff_temp, dim=-1)
                if not torch.isfinite(probs).all():
                    raise RuntimeError("Non-finite probabilities encountered during BERT inference.")

                logits_np = logits.detach().cpu().numpy()
                probs_np = probs.detach().cpu().numpy()
                per_item_ms = ((time.perf_counter() - chunk_t0) * 1000.0) / max(len(chunk), 1)

                for logit_row, prob_row in zip(logits_np, probs_np):
                    neg_prob = float(prob_row[0])
                    pos_prob = float(prob_row[1])
                    pred = int(pos_prob >= eff_thr)
                    confidence = pos_prob if pred == 1 else neg_prob
                    results.append(
                        {
                            "label": pred,
                            "sentiment": LABEL_TO_TEXT[pred],
                            "negative_probability": neg_prob,
                            "positive_probability": pos_prob,
                            "confidence": float(confidence),
                            "logits": [float(logit_row[0]), float(logit_row[1])],
                            "is_calibrated": bool(use_calibration),
                            "temperature": float(eff_temp),
                            "applied_threshold": float(eff_thr),
                            "latency_ms": round(per_item_ms, 3),
                        }
                    )

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
        return results, total_ms

    def predict_single(
        self,
        text: str,
        use_calibration: bool = True,
        apply_cleaning: bool = True,
        temperature: Optional[float] = None,
        threshold: Optional[float] = None,
    ) -> dict[str, Any]:
        """Run locked, cached BERT inference on a single review."""
        results, total_ms = self.predict_batch(
            [text],
            use_calibration=use_calibration,
            apply_cleaning=apply_cleaning,
            temperature=temperature,
            threshold=threshold,
        )
        item = results[0]
        item["latency_ms"] = total_ms
        return item
