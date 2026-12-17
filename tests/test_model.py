import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from heartrisk import config
from heartrisk.features import build_pipeline
from heartrisk.models import METRIC_NAMES, compute_metrics, get_candidates
from heartrisk.predict import load_model, predict_records, risk_band
from heartrisk.train import make_search


def test_candidates_cover_at_least_two_models():
    names = [c.name for c in get_candidates()]
    assert len(names) >= 2
    assert {"logistic_regression", "random_forest"} <= set(names)
    for c in get_candidates():
        assert c.search in {"grid", "random"}
        assert all(k.startswith("clf__") for k in c.params)


@pytest.mark.parametrize("candidate", get_candidates(), ids=lambda c: c.name)
def test_each_candidate_trains_and_outputs_probabilities(candidate, clean_df):
    pipe = build_pipeline(candidate.estimator)
    pipe.fit(clean_df[config.INPUT_FEATURES], clean_df[config.TARGET])
    proba = pipe.predict_proba(clean_df[config.INPUT_FEATURES])
    assert proba.shape == (len(clean_df), 2)
    assert np.allclose(proba.sum(axis=1), 1)


def test_search_runs_with_small_budget(clean_df):
    cand = get_candidates()[0]
    cand.params = {"clf__C": [0.1, 1.0]}
    search = make_search(cand, StratifiedKFold(3, shuffle=True, random_state=0))
    search.n_jobs = 1
    search.fit(clean_df[config.INPUT_FEATURES], clean_df[config.TARGET])
    assert "mean_test_roc_auc" in search.cv_results_
    assert 0 <= search.best_score_ <= 1


def test_compute_metrics_perfect_and_ranges():
    y = np.array([0, 0, 1, 1])
    m = compute_metrics(y, y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert set(m) == set(METRIC_NAMES)
    assert all(v == 1.0 for v in m.values())
    m2 = compute_metrics(y, np.array([1, 0, 0, 1]), np.array([0.6, 0.4, 0.3, 0.7]))
    assert all(0 <= v <= 1 for v in m2.values())


def test_model_roundtrip_and_prediction_contract(model_artifacts, sample_patient):
    model = load_model(model_artifacts)
    reloaded = joblib.load(model_artifacts)
    res = predict_records(model, [sample_patient])[0]
    assert set(res) == {"prediction", "label", "probability_disease", "confidence", "risk_band"}
    assert res["prediction"] in (0, 1)
    assert 0.5 <= res["confidence"] <= 1
    p2 = reloaded.predict_proba(pd.DataFrame([sample_patient])[config.INPUT_FEATURES])[0, 1]
    assert res["probability_disease"] == pytest.approx(p2, abs=1e-4)


def test_prediction_handles_missing_optional_fields(model_artifacts, sample_patient):
    sample_patient.update({"ca": None, "thal": None})
    res = predict_records(load_model(model_artifacts), [sample_patient])
    assert len(res) == 1


@pytest.mark.parametrize("p,band", [(0.1, "low"), (0.45, "moderate"), (0.9, "high")])
def test_risk_band(p, band):
    assert risk_band(p) == band
