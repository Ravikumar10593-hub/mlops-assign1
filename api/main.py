"""FastAPI service exposing the heart-disease model.

Run locally:  uvicorn api.main:app --reload --port 8000
Swagger UI:   http://localhost:8000/docs
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from api.monitoring import (MODEL_INFO, RequestLoggingMiddleware, configure_logging,
                            observe_prediction)
from api.schemas import BatchRequest, BatchResponse, PatientFeatures, PredictionResponse
from heartrisk import config
from heartrisk.predict import load_metadata, load_model, predict_records

logger = configure_logging()
STATE = {"model": None, "metadata": {}}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.environ.get("MODEL_PATH", config.MODEL_PATH))
    meta_path = Path(os.environ.get("MODEL_METADATA_PATH", model_path.with_name(
        config.METADATA_PATH.name)))
    try:
        STATE["model"] = load_model(model_path)
        STATE["metadata"] = load_metadata(meta_path)
        name = STATE["metadata"].get("model_name", "unknown")
        version = STATE["metadata"].get("model_version", "unknown")
        MODEL_INFO.labels(name, version).set(1)
        logger.info("model loaded", extra={"extra_fields": {"path": str(model_path),
                                                            "model_name": name}})
    except FileNotFoundError:
        logger.error("model file not found", extra={"extra_fields": {"path": str(model_path)}})
    yield
    STATE["model"] = None


app = FastAPI(
    title="Heart Disease Risk API",
    description="Predicts presence of heart disease from UCI Cleveland features. "
                "MLOps Assignment 01 - Ravi Kumar (2025aa05746).",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(RequestLoggingMiddleware, logger=logger)


def _require_model():
    if STATE["model"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return STATE["model"]


def _predict(model, records: list) -> list:
    meta = STATE["metadata"]
    results = predict_records(model, records, threshold=meta.get("decision_threshold", 0.5))
    return [{**r, "model_name": meta.get("model_name", "unknown"),
             "model_version": meta.get("model_version", "unknown")} for r in results]


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["ops"])
def health():
    """Liveness probe."""
    return {"status": "ok"}


@app.get("/ready", tags=["ops"])
def ready():
    """Readiness probe: 200 only when the model is loaded."""
    _require_model()
    return {"status": "ready", "model": STATE["metadata"].get("model_name", "unknown")}


@app.get("/model-info", tags=["ops"])
def model_info():
    _require_model()
    return STATE["metadata"]


@app.get("/metrics", tags=["ops"], include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
def predict(patient: PatientFeatures, request: Request):
    """Predict heart-disease presence and confidence for one patient."""
    model = _require_model()
    features = patient.model_dump()
    result = _predict(model, [features])[0]
    observe_prediction(features, result)
    logger.info("prediction", extra={"extra_fields": {
        "request_id": getattr(request.state, "request_id", None),
        "prediction": result["prediction"],
        "probability_disease": result["probability_disease"],
    }})
    return result


@app.post("/predict/batch", response_model=BatchResponse, tags=["inference"])
def predict_batch(batch: BatchRequest):
    """Predict for up to 500 patients in one call."""
    model = _require_model()
    records = [p.model_dump() for p in batch.patients]
    results = _predict(model, records)
    for features, result in zip(records, results):
        observe_prediction(features, result)
    return {"predictions": results}
