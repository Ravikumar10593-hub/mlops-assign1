# Heart Disease Risk API - production image
# Build:  docker build -t heart-risk-api:1.0.0 .
# Run:    docker run --rm -p 8000:8000 heart-risk-api:1.0.0
FROM python:3.11-slim

LABEL org.opencontainers.image.title="heart-risk-api" \
      org.opencontainers.image.description="Heart disease risk prediction API (MLOps A01)" \
      org.opencontainers.image.authors="Ravi Kumar <2025aa05746>"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MODEL_PATH=/app/models/heart_model.joblib \
    LOG_LEVEL=INFO

WORKDIR /app

# libgomp is required by xgboost at runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

COPY heartrisk/ heartrisk/
COPY api/ api/
COPY models/heart_model.joblib models/model_metadata.json models/

RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=4)" || exit 1

# Single worker per container keeps Prometheus metrics consistent; scale with replicas.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
