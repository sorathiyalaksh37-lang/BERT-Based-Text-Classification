"""Pydantic v2 request and response schemas for the BERT sentiment API."""

from app.backend.schemas.sentiment import (
    MAX_BATCH_SIZE,
    MAX_TEXT_CHARS,
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictionResponse,
)

__all__ = [
    "MAX_BATCH_SIZE",
    "MAX_TEXT_CHARS",
    "BatchPredictRequest",
    "BatchPredictResponse",
    "HealthResponse",
    "ModelInfoResponse",
    "PredictRequest",
    "PredictionResponse",
]
