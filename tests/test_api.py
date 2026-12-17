import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(model_artifacts, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(model_artifacts))
    from api.main import app
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_ready_and_model_info(client):
    assert client.get("/ready").status_code == 200
    info = client.get("/model-info").json()
    assert info["model_name"] == "test_logreg"


def test_predict_returns_prediction_and_confidence(client, sample_patient):
    r = client.post("/predict", json=sample_patient)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in (0, 1)
    assert body["label"] in ("disease", "no_disease")
    assert 0 <= body["probability_disease"] <= 1
    assert 0.5 <= body["confidence"] <= 1
    assert body["model_name"] == "test_logreg"
    assert "X-Request-ID" in r.headers


def test_predict_accepts_null_optional_fields(client, sample_patient):
    sample_patient.update({"ca": None, "thal": None})
    assert client.post("/predict", json=sample_patient).status_code == 200


@pytest.mark.parametrize("field,value", [("age", -5), ("cp", 9), ("chol", "high")])
def test_predict_rejects_invalid_input(client, sample_patient, field, value):
    sample_patient[field] = value
    assert client.post("/predict", json=sample_patient).status_code == 422


def test_predict_rejects_missing_and_unknown_fields(client, sample_patient):
    bad = dict(sample_patient)
    bad.pop("age")
    assert client.post("/predict", json=bad).status_code == 422
    assert client.post("/predict", json={**sample_patient, "foo": 1}).status_code == 422


def test_batch_predict(client, sample_patient):
    r = client.post("/predict/batch", json={"patients": [sample_patient, sample_patient]})
    assert r.status_code == 200
    assert len(r.json()["predictions"]) == 2


def test_metrics_exposed_after_prediction(client, sample_patient):
    client.post("/predict", json=sample_patient)
    text = client.get("/metrics").text
    assert "heart_api_requests_total" in text
    assert "heart_api_predictions_total" in text
    assert "heart_api_request_latency_seconds_bucket" in text


def test_predict_returns_503_without_model(monkeypatch, tmp_path, sample_patient):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    from api.main import app
    with TestClient(app) as c:
        assert c.get("/ready").status_code == 503
        assert c.post("/predict", json=sample_patient).status_code == 503
