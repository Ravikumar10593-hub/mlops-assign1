"""Structured request logging and Prometheus metrics for the API."""
import json
import logging
import os
import sys
import time
import uuid
from logging.handlers import RotatingFileHandler

from prometheus_client import Counter, Gauge, Histogram, Summary
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

REQUESTS = Counter("heart_api_requests_total", "HTTP requests",
                   ["method", "endpoint", "status"])
LATENCY = Histogram("heart_api_request_latency_seconds", "Request latency",
                    ["endpoint"], buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
IN_PROGRESS = Gauge("heart_api_requests_in_progress", "Requests being served")
PREDICTIONS = Counter("heart_api_predictions_total", "Predictions served",
                      ["label", "risk_band"])
PROBABILITY = Histogram("heart_api_prediction_probability", "Predicted P(disease)",
                        buckets=[i / 10 for i in range(1, 11)])
INPUT_FEATURE = Summary("heart_api_input_feature", "Incoming feature values (drift watch)",
                        ["feature"])
MODEL_INFO = Gauge("heart_api_model_info", "Loaded model (value 1)",
                   ["model_name", "model_version"])

DRIFT_FEATURES = ("age", "trestbps", "chol", "thalach", "oldpeak")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        payload.update(getattr(record, "extra_fields", {}))
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging() -> logging.Logger:
    logger = logging.getLogger("heart_api")
    if logger.handlers:
        return logger
    logger.setLevel(os.environ.get("LOG_LEVEL", "INFO"))
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(JsonFormatter())
    logger.addHandler(stream)
    log_file = os.environ.get("LOG_FILE")
    if log_file:
        os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
        fh = RotatingFileHandler(log_file, maxBytes=5_000_000, backupCount=3)
        fh.setFormatter(JsonFormatter())
        logger.addHandler(fh)
    logger.propagate = False
    return logger


def observe_prediction(features: dict, result: dict) -> None:
    PREDICTIONS.labels(result["label"], result["risk_band"]).inc()
    PROBABILITY.observe(result["probability_disease"])
    for name in DRIFT_FEATURES:
        if features.get(name) is not None:
            INPUT_FEATURE.labels(name).observe(float(features[name]))


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Adds X-Request-ID, logs one JSON line per request and records metrics."""

    def __init__(self, app, logger: logging.Logger):
        super().__init__(app)
        self.logger = logger

    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        request.state.request_id = request_id
        start = time.perf_counter()
        IN_PROGRESS.inc()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            IN_PROGRESS.dec()
            elapsed = time.perf_counter() - start
            route = request.scope.get("route")
            endpoint = getattr(route, "path", "unmatched")
            if endpoint != "/metrics":
                REQUESTS.labels(request.method, endpoint, str(status)).inc()
                LATENCY.labels(endpoint).observe(elapsed)
            self.logger.info("request", extra={"extra_fields": {
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": status,
                "latency_ms": round(elapsed * 1000, 2),
                "client": request.client.host if request.client else None,
            }})
