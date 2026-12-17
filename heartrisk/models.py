"""Candidate classifiers, their hyper-parameter search spaces and metrics."""
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, make_scorer, precision_score,
                             recall_score, roc_auc_score)
from sklearn.svm import SVC
from xgboost import XGBClassifier

from heartrisk import config

SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}
METRIC_NAMES = list(SCORING)


@dataclass
class Candidate:
    name: str
    estimator: object
    search: str  # "grid" or "random"
    params: dict = field(default_factory=dict)
    n_iter: int = 0


def get_candidates(random_state: int = config.RANDOM_STATE) -> list:
    """Model zoo. Grid search for small spaces, randomized search for large ones."""
    return [
        Candidate(
            name="logistic_regression",
            estimator=LogisticRegression(solver="liblinear", max_iter=5000,
                                         random_state=random_state),
            search="grid",
            params={
                "clf__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
                "clf__penalty": ["l1", "l2"],
                "clf__class_weight": [None, "balanced"],
            },
        ),
        Candidate(
            name="random_forest",
            estimator=RandomForestClassifier(random_state=random_state, n_jobs=1),
            search="random",
            n_iter=30,
            params={
                "clf__n_estimators": randint(100, 600),
                "clf__max_depth": [None, 3, 4, 5, 6, 8, 10],
                "clf__min_samples_leaf": randint(1, 10),
                "clf__max_features": ["sqrt", "log2", 0.5],
                "clf__class_weight": [None, "balanced"],
            },
        ),
        Candidate(
            name="xgboost",
            estimator=XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                                    tree_method="hist", n_jobs=1,
                                    random_state=random_state),
            search="random",
            n_iter=30,
            params={
                "clf__n_estimators": randint(50, 400),
                "clf__max_depth": randint(2, 6),
                "clf__learning_rate": loguniform(0.01, 0.3),
                "clf__subsample": uniform(0.6, 0.4),
                "clf__colsample_bytree": uniform(0.5, 0.5),
                "clf__min_child_weight": randint(1, 8),
                "clf__reg_lambda": loguniform(0.1, 10),
            },
        ),
        Candidate(
            name="svm_rbf",
            estimator=SVC(kernel="rbf", probability=True, random_state=random_state),
            search="grid",
            params={
                "clf__C": [0.1, 0.3, 1.0, 3.0, 10.0],
                "clf__gamma": ["scale", 0.01, 0.03, 0.1],
            },
        ),
    ]


def compute_metrics(y_true, y_pred, y_proba) -> dict:
    y_true = np.asarray(y_true)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }
