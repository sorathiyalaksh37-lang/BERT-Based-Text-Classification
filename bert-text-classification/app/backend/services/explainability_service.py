"""Token-level explainability service reusing the cached BERT model and tokenizer.

Implements Integrated Gradients (and fast Gradient x Input) directly in PyTorch
over BERT input embeddings (`inputs_embeds`), avoiding duplicate model loading
and ensuring Apple Silicon MPS + calibration consistency.
"""

from __future__ import annotations

import time
from typing import Any, Optional

import numpy as np
import torch

from app.backend.services.sentiment_service import CachedBertSentimentService
from src.models.bert.predictor import LABEL_TO_TEXT
from src.preprocessing.text_cleaner import clean_text

LIMITATION_NOTE = (
    "These scores indicate how strongly individual tokens contributed to the model "
    "output under the selected explanation method. They are not proof of causal reasoning."
)


def _merge_wordpiece_attributions(
    tokens: list[str],
    scores: list[float],
    special_tokens: set[str],
) -> list[dict[str, Any]]:
    """Filter special/pad tokens and merge WordPiece '##' subwords into readable words."""
    merged_tokens: list[str] = []
    merged_scores: list[float] = []

    for tok, sc in zip(tokens, scores):
        if tok in special_tokens:
            continue
        if tok.startswith("##") and merged_tokens:
            merged_tokens[-1] = merged_tokens[-1] + tok[2:]
            merged_scores[-1] = merged_scores[-1] + float(sc)
        else:
            merged_tokens.append(tok)
            merged_scores.append(float(sc))

    if not merged_scores:
        return []

    max_abs = max(abs(s) for s in merged_scores)
    neutral_cutoff = 0.08 * max_abs if max_abs > 1e-12 else 0.0

    results: list[dict[str, Any]] = []
    for tok, sc in zip(merged_tokens, merged_scores):
        if abs(sc) <= neutral_cutoff:
            contrib = "neutral"
        elif sc > 0:
            contrib = "positive"
        else:
            contrib = "negative"
        results.append(
            {
                "token": tok,
                "score": round(float(sc), 6),
                "contribution": contrib,
            }
        )
    return results


class BertExplainabilityService:
    """Computes token attributions using the shared CachedBertSentimentService."""

    def __init__(self, sentiment_service: CachedBertSentimentService) -> None:
        self.sentiment_service = sentiment_service

    def explain(
        self,
        text: str,
        use_calibration: bool = True,
        apply_cleaning: bool = True,
        temperature: Optional[float] = None,
        threshold: Optional[float] = None,
        method: str = "integrated_gradients",
        n_steps: int = 16,
    ) -> dict[str, Any]:
        """Explain a single review prediction with Integrated Gradients or Gradient x Input."""
        svc = self.sentiment_service
        if not svc.model_loaded or svc.model is None or svc.tokenizer is None:
            raise RuntimeError("BERT sentiment model is not loaded.")

        if method not in ("integrated_gradients", "gradient_x_input"):
            raise ValueError(f"Unsupported explanation method: {method!r}")

        if use_calibration:
            eff_temp = float(temperature) if temperature is not None else svc.default_temperature
            eff_thr = float(threshold) if threshold is not None else svc.default_threshold
        else:
            eff_temp = float(temperature) if temperature is not None else 1.0
            eff_thr = float(threshold) if threshold is not None else 0.50

        if not np.isfinite(eff_temp) or eff_temp <= 0.0:
            raise ValueError(f"temperature must be finite and > 0, got {eff_temp}")
        if not np.isfinite(eff_thr) or not (0.0 <= eff_thr <= 1.0):
            raise ValueError(f"threshold must be finite and in [0.0, 1.0], got {eff_thr}")

        processed = clean_text(text) if apply_cleaning else text
        max_len = int(svc.settings.max_seq_length)

        t0 = time.perf_counter()
        with svc._lock:
            tokenizer = svc.tokenizer
            model = svc.model
            device = svc.device

            # Check whether full text exceeds max_length before truncation
            full_encoded = tokenizer(
                processed,
                add_special_tokens=True,
                truncation=False,
                padding=False,
            )
            truncated = len(full_encoded["input_ids"]) > max_len

            encoded = tokenizer(
                processed,
                add_special_tokens=True,
                truncation=True,
                max_length=max_len,
                padding=False,
                return_attention_mask=True,
                return_token_type_ids=True,
            )
            input_ids_list = list(encoded["input_ids"])
            mask_list = list(encoded["attention_mask"])
            type_list = list(encoded.get("token_type_ids", [0] * len(input_ids_list)))

            input_ids = torch.tensor([input_ids_list], dtype=torch.long, device=device)
            attention_mask = torch.tensor([mask_list], dtype=torch.long, device=device)
            token_type_ids = torch.tensor([type_list], dtype=torch.long, device=device)

            # 1. Exact forward prediction matching CachedBertSentimentService
            with torch.inference_mode():
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                ).logits
                probs = torch.softmax(logits / eff_temp, dim=-1)[0]
                neg_prob = float(probs[0].item())
                pos_prob = float(probs[1].item())

            pred = int(pos_prob >= eff_thr)
            confidence = pos_prob if pred == 1 else neg_prob

            # 2. Compute input embedding attributions toward positive-class probability
            emb_layer = model.get_input_embeddings()
            with torch.no_grad():
                target_embeds = emb_layer(input_ids).detach()
                baseline_embeds = torch.zeros_like(target_embeds)

            if method == "gradient_x_input":
                embeds = target_embeds.clone().detach().requires_grad_(True)
                out_logits = model(
                    inputs_embeds=embeds,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                ).logits
                target_score = torch.softmax(out_logits / eff_temp, dim=-1)[0, 1]
                grads = torch.autograd.grad(target_score, embeds)[0]
                attr = (embeds * grads).sum(dim=-1).squeeze(0).detach().cpu().tolist()
            else:
                # Integrated Gradients: Riemann midpoint approximation along alpha in (0, 1]
                total_grads = torch.zeros_like(target_embeds)
                alphas = torch.linspace(1.0 / n_steps, 1.0, steps=n_steps, device=device)
                for alpha in alphas:
                    step_embeds = (baseline_embeds + alpha * (target_embeds - baseline_embeds)).detach()
                    step_embeds.requires_grad_(True)
                    out_logits = model(
                        inputs_embeds=step_embeds,
                        attention_mask=attention_mask,
                        token_type_ids=token_type_ids,
                    ).logits
                    target_score = torch.softmax(out_logits / eff_temp, dim=-1)[0, 1]
                    step_grad = torch.autograd.grad(target_score, step_embeds)[0]
                    total_grads += step_grad.detach()

                avg_grads = total_grads / float(n_steps)
                ig = (target_embeds - baseline_embeds) * avg_grads
                attr = ig.sum(dim=-1).squeeze(0).detach().cpu().tolist()

            raw_tokens = tokenizer.convert_ids_to_tokens(input_ids_list)
            special_set = set(getattr(tokenizer, "all_special_tokens", ["[CLS]", "[SEP]", "[PAD]"]))
            word_attrs = _merge_wordpiece_attributions(raw_tokens, attr, special_set)

        top_pos = sorted(
            [w for w in word_attrs if w["score"] > 0],
            key=lambda x: x["score"],
            reverse=True,
        )[:8]
        top_neg = sorted(
            [w for w in word_attrs if w["score"] < 0],
            key=lambda x: x["score"],
        )[:8]

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "text": text,
            "label": pred,
            "sentiment": LABEL_TO_TEXT[pred],
            "negative_probability": neg_prob,
            "positive_probability": pos_prob,
            "confidence": float(confidence),
            "is_calibrated": bool(use_calibration),
            "temperature": float(eff_temp),
            "applied_threshold": float(eff_thr),
            "method": method,
            "truncated": bool(truncated),
            "token_count": len(word_attrs),
            "tokens": word_attrs,
            "top_positive_tokens": top_pos,
            "top_negative_tokens": top_neg,
            "latency_ms": latency_ms,
            "limitation_note": LIMITATION_NOTE,
        }
