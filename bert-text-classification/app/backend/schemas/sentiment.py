"""Pydantic v2 request/response schemas with strict validation."""

from __future__ import annotations

import math
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_TEXT_CHARS = 10_000
MAX_BATCH_SIZE = 64


def _validate_review_text(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("Review text must be a string.")
    if value.strip() == "":
        raise ValueError("Review text must not be empty or whitespace-only.")
    if len(value) > MAX_TEXT_CHARS:
        raise ValueError(
            f"Review text exceeds maximum allowed length of {MAX_TEXT_CHARS} characters."
        )
    return value


def _validate_temperature(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("temperature must be a finite number greater than 0.")
    return float(value)


def _validate_threshold(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    if not math.isfinite(value) or not (0.0 <= value <= 1.0):
        raise ValueError("threshold must be a finite number between 0.0 and 1.0.")
    return float(value)


class PredictRequest(BaseModel):
    """Single-review sentiment prediction request."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., description="Movie review text to classify.")
    use_calibration: bool = Field(
        default=True,
        description="Apply saved temperature scaling and optimized threshold.",
    )
    apply_cleaning: bool = Field(
        default=True,
        description="Apply conservative HTML/whitespace preprocessing before tokenization.",
    )
    temperature: Optional[float] = Field(
        default=None,
        description="Optional positive temperature override.",
    )
    threshold: Optional[float] = Field(
        default=None,
        description="Optional positive-class decision threshold override in [0, 1].",
    )

    @field_validator("text")
    @classmethod
    def check_text(cls, v: str) -> str:
        return _validate_review_text(v)

    @field_validator("temperature")
    @classmethod
    def check_temperature(cls, v: Optional[float]) -> Optional[float]:
        return _validate_temperature(v)

    @field_validator("threshold")
    @classmethod
    def check_threshold(cls, v: Optional[float]) -> Optional[float]:
        return _validate_threshold(v)


class BatchPredictRequest(BaseModel):
    """Batch sentiment prediction request."""

    model_config = ConfigDict(extra="forbid")

    texts: list[str] = Field(
        ...,
        description="List of movie review texts to classify.",
    )
    use_calibration: bool = Field(
        default=True,
        description="Apply saved temperature scaling and optimized threshold.",
    )
    apply_cleaning: bool = Field(
        default=True,
        description="Apply conservative HTML/whitespace preprocessing before tokenization.",
    )
    temperature: Optional[float] = Field(
        default=None,
        description="Optional positive temperature override.",
    )
    threshold: Optional[float] = Field(
        default=None,
        description="Optional positive-class decision threshold override in [0, 1].",
    )

    @field_validator("texts")
    @classmethod
    def check_texts(cls, v: list[str]) -> list[str]:
        if len(v) == 0:
            raise ValueError("texts must not be empty.")
        if len(v) > MAX_BATCH_SIZE:
            raise ValueError(
                f"Batch size {len(v)} exceeds maximum allowed size of {MAX_BATCH_SIZE}."
            )
        return [_validate_review_text(item) for item in v]

    @field_validator("temperature")
    @classmethod
    def check_temperature(cls, v: Optional[float]) -> Optional[float]:
        return _validate_temperature(v)

    @field_validator("threshold")
    @classmethod
    def check_threshold(cls, v: Optional[float]) -> Optional[float]:
        return _validate_threshold(v)


class PredictionResponse(BaseModel):
    """Single-review sentiment prediction response."""

    label: Literal[0, 1]
    sentiment: Literal["NEGATIVE", "POSITIVE"]
    negative_probability: float
    positive_probability: float
    confidence: float
    logits: list[float]
    is_calibrated: bool
    temperature: float
    applied_threshold: float
    latency_ms: float


class BatchPredictResponse(BaseModel):
    """Batch sentiment prediction response."""

    count: int
    results: list[PredictionResponse]
    total_latency_ms: float


class HealthResponse(BaseModel):
    """Service readiness and model status response (no internal paths exposed)."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    calibration_loaded: bool
    device: str
    default_use_calibration: bool = True


class ModelInfoResponse(BaseModel):
    """Public model, calibration, and validation summary (no internal paths exposed)."""

    model_name: str
    model_class: str
    best_epoch: Optional[int] = None
    max_seq_length: int
    num_labels: int
    labels: dict[str, str]
    calibration_enabled_by_default: bool
    default_temperature: float
    default_threshold: float
    validation_summary: Optional[dict[str, Any]] = None


VALID_EXPLAIN_METHODS = ("integrated_gradients", "gradient_x_input")


class ExplainRequest(BaseModel):
    """Single-review explainability request."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., description="Movie review text to explain.")
    use_calibration: bool = Field(
        default=True,
        description="Explain the calibrated prediction (or baseline if false).",
    )
    apply_cleaning: bool = Field(
        default=True,
        description="Apply conservative HTML/whitespace preprocessing before tokenization.",
    )
    temperature: Optional[float] = Field(
        default=None,
        description="Optional positive temperature override.",
    )
    threshold: Optional[float] = Field(
        default=None,
        description="Optional positive-class decision threshold override in [0, 1].",
    )
    method: Literal["integrated_gradients", "gradient_x_input"] = Field(
        default="integrated_gradients",
        description="Token attribution method.",
    )
    n_steps: int = Field(
        default=16,
        ge=2,
        le=64,
        description="Number of integration steps for Integrated Gradients.",
    )

    @field_validator("text")
    @classmethod
    def check_text(cls, v: str) -> str:
        return _validate_review_text(v)

    @field_validator("temperature")
    @classmethod
    def check_temperature(cls, v: Optional[float]) -> Optional[float]:
        return _validate_temperature(v)

    @field_validator("threshold")
    @classmethod
    def check_threshold(cls, v: Optional[float]) -> Optional[float]:
        return _validate_threshold(v)


class TokenAttribution(BaseModel):
    """Attribution score for a single word or token."""

    token: str
    score: float
    contribution: Literal["positive", "negative", "neutral"]


class ExplainResponse(BaseModel):
    """Token attribution explanation for a single movie review."""

    text: str
    label: Literal[0, 1]
    sentiment: Literal["NEGATIVE", "POSITIVE"]
    negative_probability: float
    positive_probability: float
    confidence: float
    is_calibrated: bool
    temperature: float
    applied_threshold: float
    method: Literal["integrated_gradients", "gradient_x_input"]
    truncated: bool
    token_count: int
    tokens: list[TokenAttribution]
    top_positive_tokens: list[TokenAttribution]
    top_negative_tokens: list[TokenAttribution]
    latency_ms: float
    limitation_note: str
