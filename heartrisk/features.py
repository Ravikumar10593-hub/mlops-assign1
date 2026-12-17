"""Feature engineering and the reusable preprocessing pipeline."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from heartrisk import config


class ClinicalFeatureAdder(BaseEstimator, TransformerMixin):
    """Adds domain-driven features.

    * ``hr_achieved_pct`` - max heart rate achieved as a fraction of the
      age-predicted maximum (220 - age); low values indicate chronotropic
      incompetence, a known cardiac risk marker.
    * ``high_chol`` - serum cholesterol >= ``chol_threshold`` mg/dl
      (borderline-high cut-off from clinical guidelines).
    """

    def __init__(self, chol_threshold: float = 240.0):
        self.chol_threshold = chol_threshold

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        X["hr_achieved_pct"] = X["thalach"] / (220.0 - X["age"])
        X["high_chol"] = np.where(X["chol"].isna(), np.nan,
                                  (X["chol"] >= self.chol_threshold).astype(float))
        return X


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    binary = SimpleImputer(strategy="most_frequent")
    return ColumnTransformer([
        ("num", numeric, config.NUMERIC_FEATURES + config.ENGINEERED_NUMERIC),
        ("cat", categorical, config.CATEGORICAL_FEATURES),
        ("bin", binary, config.BINARY_FEATURES + config.ENGINEERED_BINARY),
    ], remainder="drop", verbose_feature_names_out=True)


def build_pipeline(estimator) -> Pipeline:
    """Full inference pipeline: raw patient record -> probability."""
    return Pipeline([
        ("clinical", ClinicalFeatureAdder()),
        ("preprocess", build_preprocessor()),
        ("clf", estimator),
    ])


def transformed_feature_names(pipeline: Pipeline) -> list:
    return list(pipeline.named_steps["preprocess"].get_feature_names_out())
