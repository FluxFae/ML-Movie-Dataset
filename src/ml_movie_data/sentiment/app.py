"""FastAPI ONNX INT8 sentiment inference service for Hugging Face Spaces (CPU Free)."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Protocol

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


class SentimentPredictorProtocol(Protocol):
    """Minimal predictor interface enabling clean dependency injection in tests."""

    def predict_one(self, text: str) -> dict[str, Any]: ...

    def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]: ...


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10_000, description="Movie review text")


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=32, description="List of movie reviews")


def _load_metrics_file(metrics_path: Path) -> dict[str, Any] | None:
    if not metrics_path.exists():
        return None
    return dict(json.loads(metrics_path.read_text(encoding="utf-8")))


def create_app(
    *,
    predictor: SentimentPredictorProtocol | None = None,
    model_dir: Path | None = None,
    metrics_path: Path | None = None,
) -> FastAPI:
    """Create FastAPI sentiment app with lazy ONNX model loading."""
    resolved_model_dir = model_dir or Path(
        os.getenv("SENTIMENT_MODEL_DIR", "artifacts/sentiment/onnx_int8")
    )
    resolved_metrics_path = metrics_path or Path(
        os.getenv("SENTIMENT_METRICS_PATH", "artifacts/sentiment/sentiment_metrics.json")
    )

    state: dict[str, Any] = {"predictor": predictor}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["predictor"] is None and (resolved_model_dir / "model_int8.onnx").exists():
            from ml_movie_data.sentiment.inference import OnnxSentimentPredictor

            state["predictor"] = OnnxSentimentPredictor(resolved_model_dir)
        yield

    application = FastAPI(
        title="ML Movie Sentiment API (ONNX INT8)",
        version="0.1.0",
        description="ACL-IMDB fine-tuned DistilRoBERTa ONNX INT8 inference service.",
        lifespan=lifespan,
    )

    def _get_predictor() -> SentimentPredictorProtocol:
        active = state.get("predictor")
        if active is None:
            raise HTTPException(status_code=503, detail="Sentiment ONNX model is not loaded")
        return active

    @application.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model_loaded": state.get("predictor") is not None,
            "runtime": "onnxruntime-cpu-int8",
        }

    @application.get("/metrics")
    def metrics() -> dict[str, Any]:
        payload = _load_metrics_file(resolved_metrics_path)
        if payload is None:
            raise HTTPException(status_code=404, detail="sentiment_metrics.json not found")
        return payload

    @application.post("/predict")
    def predict(req: PredictRequest) -> dict[str, Any]:
        cleaned = req.text.strip()
        if not cleaned:
            raise HTTPException(status_code=422, detail="Review text must not be whitespace-only")
        return _get_predictor().predict_one(cleaned)

    @application.post("/predict/batch")
    def predict_batch(req: BatchPredictRequest) -> dict[str, Any]:
        cleaned = [item.strip() for item in req.texts]
        if any(not item for item in cleaned):
            raise HTTPException(status_code=422, detail="All review texts must be non-empty")
        predictions = _get_predictor().predict_batch(cleaned)
        return {"count": len(predictions), "predictions": predictions}

    return application


app = create_app()
