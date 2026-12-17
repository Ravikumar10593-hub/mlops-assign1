import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from heartrisk import config
from heartrisk.features import (ClinicalFeatureAdder, build_pipeline,
                                build_preprocessor, transformed_feature_names)


def test_clinical_features_values():
    X = pd.DataFrame({"age": [40, 60], "thalach": [180, 100], "chol": [250, np.nan]})
    out = ClinicalFeatureAdder().transform(X)
    assert np.isclose(out.loc[0, "hr_achieved_pct"], 180 / 180)
    assert np.isclose(out.loc[1, "hr_achieved_pct"], 100 / 160)
    assert out.loc[0, "high_chol"] == 1.0
    assert np.isnan(out.loc[1, "high_chol"])


def test_clinical_adder_does_not_mutate_input():
    X = pd.DataFrame({"age": [40], "thalach": [180], "chol": [200]})
    ClinicalFeatureAdder().transform(X)
    assert list(X.columns) == ["age", "thalach", "chol"]


def test_preprocessor_output_is_finite_and_imputes(clean_df):
    X = ClinicalFeatureAdder().transform(clean_df[config.INPUT_FEATURES])
    Xt = build_preprocessor().fit_transform(X)
    assert Xt.shape[0] == len(clean_df)
    assert np.isfinite(Xt).all()


def test_numeric_features_are_standardised(clean_df):
    X = ClinicalFeatureAdder().transform(clean_df[config.INPUT_FEATURES])
    Xt = build_preprocessor().fit_transform(X)
    n_num = len(config.NUMERIC_FEATURES + config.ENGINEERED_NUMERIC)
    assert np.allclose(Xt[:, :n_num].mean(axis=0), 0, atol=1e-7)


def test_unknown_category_is_ignored(clean_df):
    pipe = build_pipeline(LogisticRegression(max_iter=500))
    pipe.fit(clean_df[config.INPUT_FEATURES], clean_df[config.TARGET])
    row = clean_df[config.INPUT_FEATURES].head(1).copy()
    row["restecg"] = 9  # unseen code
    assert pipe.predict_proba(row).shape == (1, 2)


def test_feature_names_include_engineered(clean_df):
    pipe = build_pipeline(LogisticRegression(max_iter=500))
    pipe.fit(clean_df[config.INPUT_FEATURES], clean_df[config.TARGET])
    names = transformed_feature_names(pipe)
    assert "num__hr_achieved_pct" in names
    assert "bin__high_chol" in names
    assert any(n.startswith("cat__cp_") for n in names)
