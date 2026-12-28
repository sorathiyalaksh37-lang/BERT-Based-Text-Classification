"""Backend configuration settings for the BERT Sentiment Classification API."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from src.config.settings import DEFAULT_MAX_SEQ_LENGTH, EXPERIMENTS_DIR, MODELS_DIR


def _parse_cors_origins(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return (
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        )
    return tuple(origin.strip() for origin in raw.split(",") if origin.strip())


@dataclass(frozen=True)
class BackendSettings:
    """Immutable configuration for the FastAPI sentiment service."""

    app_title: str = "BERT Sentiment Classification API"
    app_version: str = "1.0.0"
    api_prefix: str = "/api/v1"

    checkpoint_dir: Path = MODELS_DIR / "bert" / "best_checkpoint"
    temperature_scaler_path: Path = (
        EXPERIMENTS_DIR
        / "bert"
        / "phase8_calibration"
        / "temperature_scaling"
        / "temperature_scaler.json"
    )
    selected_threshold_path: Path = (
        EXPERIMENTS_DIR
        / "bert"
        / "phase8_calibration"
        / "threshold_optimization"
        / "selected_threshold.json"
    )
    comparison_metrics_path: Path = (
        EXPERIMENTS_DIR
        / "bert"
        / "phase8_calibration"
        / "model_comparison"
        / "three_configuration_comparison.json"
    )

    max_text_length_chars: int = 10_000
    max_batch_size: int = 64
    max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH
    inference_chunk_size: int = 16
    uvicorn_workers: int = 1

    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: _parse_cors_origins(os.getenv("BACKEND_CORS_ORIGINS"))
    )


def get_backend_settings() -> BackendSettings:
    """Return backend settings instance."""
    return BackendSettings()
