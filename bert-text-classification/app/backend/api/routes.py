"""API v1 routes for BERT Sentiment Classification."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status

from app.backend.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    ExplainRequest,
    ExplainResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictionResponse,
)
from app.backend.services import BertExplainabilityService, CachedBertSentimentService

router = APIRouter(tags=["sentiment"])


def _get_service(request: Request) -> CachedBertSentimentService:
    svc = getattr(request.app.state, "sentiment_service", None)
    if svc is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Sentiment service is not initialized.",
        )
    return svc


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    """Return service readiness and model/calibration load status."""
    svc = getattr(request.app.state, "sentiment_service", None)
    if svc is None:
        return HealthResponse(
            status="degraded",
            model_loaded=False,
            calibration_loaded=False,
            device="unknown",
            default_use_calibration=True,
        )
    return HealthResponse(**svc.get_health())


@router.get("/model-info", response_model=ModelInfoResponse)
def model_info(request: Request) -> ModelInfoResponse:
    """Return model architecture, calibration parameters, and validation summary."""
    svc = _get_service(request)
    try:
        return ModelInfoResponse(**svc.get_model_info())
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.post("/explain", response_model=ExplainResponse)
def explain_sentiment(payload: ExplainRequest, request: Request) -> ExplainResponse:
    """Explain token-level sentiment contributions for a single review."""
    svc = _get_service(request)
    explainer = BertExplainabilityService(svc)
    try:
        result = explainer.explain(
            text=payload.text,
            use_calibration=payload.use_calibration,
            apply_cleaning=payload.apply_cleaning,
            temperature=payload.temperature,
            threshold=payload.threshold,
            method=payload.method,
            n_steps=payload.n_steps,
        )
        return ExplainResponse(**result)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.post("/predict", response_model=PredictionResponse)
def predict_sentiment(payload: PredictRequest, request: Request) -> PredictionResponse:
    """Classify a single movie review using cached BERT inference."""
    svc = _get_service(request)
    try:
        result = svc.predict_single(
            text=payload.text,
            use_calibration=payload.use_calibration,
            apply_cleaning=payload.apply_cleaning,
            temperature=payload.temperature,
            threshold=payload.threshold,
        )
        return PredictionResponse(**result)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.post("/explain", response_model=ExplainResponse)
def explain_sentiment(payload: ExplainRequest, request: Request) -> ExplainResponse:
    """Explain token-level sentiment contributions for a single review."""
    svc = _get_service(request)
    explainer = BertExplainabilityService(svc)
    try:
        result = explainer.explain(
            text=payload.text,
            use_calibration=payload.use_calibration,
            apply_cleaning=payload.apply_cleaning,
            temperature=payload.temperature,
            threshold=payload.threshold,
            method=payload.method,
            n_steps=payload.n_steps,
        )
        return ExplainResponse(**result)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.post("/predict/batch", response_model=BatchPredictResponse)
def predict_sentiment_batch(
    payload: BatchPredictRequest,
    request: Request,
) -> BatchPredictResponse:
    """Classify a batch of movie reviews using cached BERT inference."""
    svc = _get_service(request)
    try:
        results, total_ms = svc.predict_batch(
            texts=payload.texts,
            use_calibration=payload.use_calibration,
            apply_cleaning=payload.apply_cleaning,
            temperature=payload.temperature,
            threshold=payload.threshold,
        )
        return BatchPredictResponse(
            count=len(results),
            results=[PredictionResponse(**r) for r in results],
            total_latency_ms=total_ms,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.post("/explain", response_model=ExplainResponse)
def explain_sentiment(payload: ExplainRequest, request: Request) -> ExplainResponse:
    """Explain token-level sentiment contributions for a single review."""
    svc = _get_service(request)
    explainer = BertExplainabilityService(svc)
    try:
        result = explainer.explain(
            text=payload.text,
            use_calibration=payload.use_calibration,
            apply_cleaning=payload.apply_cleaning,
            temperature=payload.temperature,
            threshold=payload.threshold,
            method=payload.method,
            n_steps=payload.n_steps,
        )
        return ExplainResponse(**result)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
