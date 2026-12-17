import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from heartrisk import config
from heartrisk.data import clean
from heartrisk.features import build_pipeline


def make_raw_frame(n: int = 120, seed: int = 0) -> pd.DataFrame:
    """Synthetic records in the raw UCI layout (no network needed in tests)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": rng.integers(30, 77, n),
        "sex": rng.integers(0, 2, n),
        "cp": rng.integers(1, 5, n),
        "trestbps": rng.integers(95, 190, n),
        "chol": rng.integers(130, 400, n),
        "fbs": rng.integers(0, 2, n),
        "restecg": rng.integers(0, 3, n),
        "thalach": rng.integers(90, 200, n),
        "exang": rng.integers(0, 2, n),
        "oldpeak": rng.uniform(0, 5, n).round(1),
        "slope": rng.integers(1, 4, n),
        "ca": rng.integers(0, 4, n).astype(float),
        "thal": rng.choice([3, 6, 7], n).astype(float),
    })
    risk = (df["cp"] == 4).astype(int) + df["exang"] + (df["ca"] > 0).astype(int)
    df["num"] = np.where(risk + rng.integers(0, 2, n) >= 2, rng.integers(1, 5, n), 0)
    df.loc[[3, 10], "ca"] = np.nan
    df.loc[[5], "thal"] = np.nan
    return df


@pytest.fixture
def raw_df() -> pd.DataFrame:
    return make_raw_frame()


@pytest.fixture
def clean_df(raw_df) -> pd.DataFrame:
    return clean(raw_df)


@pytest.fixture
def sample_patient() -> dict:
    return json.loads((config.ROOT / "examples" / "single_request.json").read_text())


@pytest.fixture(scope="session")
def model_artifacts(tmp_path_factory):
    df = clean(make_raw_frame(200, seed=1))
    pipe = build_pipeline(LogisticRegression(max_iter=1000))
    pipe.fit(df[config.INPUT_FEATURES], df[config.TARGET])
    out = tmp_path_factory.mktemp("model")
    model_path = out / "heart_model.joblib"
    joblib.dump(pipe, model_path)
    (out / "model_metadata.json").write_text(json.dumps({
        "model_name": "test_logreg", "model_version": "0.0.test", "decision_threshold": 0.5}))
    return model_path
