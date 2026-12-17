"""Train, tune and compare classifiers with full MLflow experiment tracking.

Usage:
    python -m heartrisk.train
    mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse the runs

Each model gets a parent MLflow run (best params, CV + test metrics, plots,
serialized pipeline) with one nested child run per hyper-parameter trial.
The best model (by mean CV ROC-AUC) is registered in the MLflow Model Registry
and exported to ``models/heart_model.joblib`` for serving.
"""
import argparse
import json
import logging
import os
import platform
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
import skops.io
import sklearn
import xgboost
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from sklearn.metrics import classification_report
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold, train_test_split)

from heartrisk import __version__, config, plots
from heartrisk.data import load_clean
from heartrisk.features import build_pipeline, transformed_feature_names
from heartrisk.models import METRIC_NAMES, SCORING, compute_metrics, get_candidates

logger = logging.getLogger(__name__)

AUTHOR_TAGS = {"author": "Ravi Kumar", "student_id": "2025aa05746"}


def setup_mlflow() -> str:
    uri = os.environ.get("MLFLOW_TRACKING_URI",
                         f"sqlite:///{(config.ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(config.EXPERIMENT_NAME) is None:
        mlflow.create_experiment(config.EXPERIMENT_NAME,
                                 artifact_location=(config.ROOT / "mlruns").as_uri(),
                                 tags=AUTHOR_TAGS)
    mlflow.set_experiment(config.EXPERIMENT_NAME)
    return uri


def split_data(df: pd.DataFrame):
    X = df[config.INPUT_FEATURES].astype(float)
    y = df[config.TARGET]
    return train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y,
                            random_state=config.RANDOM_STATE)


def make_search(candidate, cv):
    pipe = build_pipeline(candidate.estimator)
    common = dict(scoring=SCORING, refit="roc_auc", cv=cv, n_jobs=-1, error_score="raise")
    if candidate.search == "grid":
        return GridSearchCV(pipe, candidate.params, **common)
    return RandomizedSearchCV(pipe, candidate.params, n_iter=candidate.n_iter,
                              random_state=config.RANDOM_STATE, **common)


def _strip(params: dict) -> dict:
    return {k.replace("clf__", ""): v for k, v in params.items()}


def _log_figure(fig, name: str) -> None:
    if fig is not None:
        mlflow.log_figure(fig, f"plots/{name}")
        plt.close(fig)


def _log_trials(name: str, cv_results: dict) -> None:
    for i, params in enumerate(cv_results["params"]):
        with mlflow.start_run(run_name=f"{name}-trial-{i:03d}", nested=True):
            mlflow.set_tags({"trial": "true", "model_family": name})
            mlflow.log_params(_strip(params))
            mlflow.log_metrics({f"cv_{m}_mean": float(cv_results[f"mean_test_{m}"][i])
                                for m in METRIC_NAMES})
            mlflow.log_metric("rank_roc_auc", int(cv_results["rank_test_roc_auc"][i]))


def train_candidate(candidate, X_train, X_test, y_train, y_test, cv) -> dict:
    logger.info("Tuning %s (%s search)", candidate.name, candidate.search)
    with mlflow.start_run(run_name=candidate.name) as run:
        mlflow.set_tags({**AUTHOR_TAGS, "model_family": candidate.name,
                         "search_type": candidate.search, "stage": "candidate"})
        search = make_search(candidate, cv)
        search.fit(X_train, y_train)
        _log_trials(candidate.name, search.cv_results_)

        best = search.best_estimator_
        idx = search.best_index_
        res = search.cv_results_
        cv_metrics = {}
        for m in METRIC_NAMES:
            cv_metrics[f"cv_{m}_mean"] = float(res[f"mean_test_{m}"][idx])
            cv_metrics[f"cv_{m}_std"] = float(res[f"std_test_{m}"][idx])

        y_proba = best.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)
        test_metrics = {f"test_{k}": v for k, v in compute_metrics(y_test, y_pred, y_proba).items()}

        mlflow.log_params({**_strip(search.best_params_),
                           "search_type": candidate.search,
                           "n_trials": len(res["params"]),
                           "cv_folds": config.CV_FOLDS,
                           "test_size": config.TEST_SIZE,
                           "random_state": config.RANDOM_STATE,
                           "n_train": len(X_train), "n_test": len(X_test)})
        mlflow.log_metrics({**cv_metrics, **test_metrics})

        title = candidate.name.replace("_", " ").title()
        _log_figure(plots.confusion_matrix_figure(y_test, y_pred, f"{title} - confusion matrix"),
                    "confusion_matrix.png")
        _log_figure(plots.roc_figure(y_test, y_proba, f"{title} - ROC (test)"), "roc_curve.png")
        _log_figure(plots.pr_figure(y_test, y_proba, f"{title} - Precision/Recall (test)"),
                    "pr_curve.png")
        _log_figure(plots.importance_figure(best, transformed_feature_names(best),
                                            f"{title} - top features"),
                    "feature_importance.png")
        mlflow.log_text(classification_report(y_test, y_pred,
                                              target_names=["no_disease", "disease"]),
                        "reports/classification_report.txt")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cv_results.csv"
            pd.DataFrame(res).drop(columns=["params"]).to_csv(path, index=False)
            mlflow.log_artifact(str(path), "reports")

        signature = infer_signature(X_train, best.predict_proba(X_train)[:, 1])
        # Our own freshly trained pipeline, so every type it contains is trusted.
        trusted = skops.io.get_untrusted_types(data=skops.io.dumps(best))
        model_info = mlflow.sklearn.log_model(best, name="model", signature=signature,
                                              input_example=X_train.head(3),
                                              skops_trusted_types=trusted)

        logger.info("%s: CV ROC-AUC %.4f +/- %.4f | test ROC-AUC %.4f",
                    candidate.name, cv_metrics["cv_roc_auc_mean"],
                    cv_metrics["cv_roc_auc_std"], test_metrics["test_roc_auc"])
        return {"model": candidate.name, "run_id": run.info.run_id,
                "model_uri": model_info.model_uri,
                "best_params": _strip(search.best_params_), "estimator": best,
                "y_proba": y_proba, **cv_metrics, **test_metrics}


def save_final_model(best: dict, n_train: int, n_test: int) -> dict:
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best["estimator"], config.MODEL_PATH)
    metadata = {
        "model_name": best["model"],
        "model_version": __version__,
        "mlflow_run_id": best["run_id"],
        "registered_model": config.REGISTERED_MODEL_NAME,
        "best_params": {k: (v.item() if hasattr(v, "item") else v)
                        for k, v in best["best_params"].items()},
        "cv_metrics": {k: round(v, 4) for k, v in best.items() if k.startswith("cv_")},
        "test_metrics": {k: round(v, 4) for k, v in best.items() if k.startswith("test_")},
        "input_features": config.INPUT_FEATURES,
        "decision_threshold": 0.5,
        "n_train": n_train,
        "n_test": n_test,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        **AUTHOR_TAGS,
    }
    config.METADATA_PATH.write_text(json.dumps(metadata, indent=2, default=str))
    logger.info("Saved final model to %s", config.MODEL_PATH)
    return metadata


def run(register: bool = True) -> pd.DataFrame:
    tracking_uri = setup_mlflow()
    logger.info("MLflow tracking URI: %s", tracking_uri)
    df = load_clean()
    X_train, X_test, y_train, y_test = split_data(df)
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True,
                         random_state=config.RANDOM_STATE)

    results = [train_candidate(c, X_train, X_test, y_train, y_test, cv)
               for c in get_candidates()]

    comparison = (pd.DataFrame([{k: v for k, v in r.items()
                                 if k not in ("estimator", "y_proba", "best_params", "model_uri")}
                                for r in results])
                  .sort_values("cv_roc_auc_mean", ascending=False)
                  .reset_index(drop=True))
    best = next(r for r in results if r["model"] == comparison.loc[0, "model"])

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    comparison.round(4).to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)
    roc_fig = plots.roc_comparison_figure({r["model"]: (y_test, r["y_proba"]) for r in results})
    roc_fig.savefig(config.FIGURES_DIR / "model_roc_comparison.png", dpi=150)
    bar_fig = plots.metric_comparison_figure(comparison)
    bar_fig.savefig(config.FIGURES_DIR / "model_cv_metrics.png", dpi=150)

    with mlflow.start_run(run_name="model-comparison"):
        mlflow.set_tags({**AUTHOR_TAGS, "stage": "selection", "best_model": best["model"]})
        mlflow.log_param("selection_metric", "cv_roc_auc_mean")
        mlflow.log_param("best_model", best["model"])
        mlflow.log_metrics({k: v for k, v in best.items()
                            if k.startswith(("cv_", "test_")) and isinstance(v, float)})
        _log_figure(roc_fig, "roc_comparison.png")
        _log_figure(bar_fig, "cv_metric_comparison.png")
        mlflow.log_table(comparison.round(4), "reports/model_comparison.json")

    if register:
        try:
            mv = mlflow.register_model(best["model_uri"], config.REGISTERED_MODEL_NAME)
            client = mlflow.MlflowClient()
            client.set_registered_model_alias(config.REGISTERED_MODEL_NAME, "champion", mv.version)
            logger.info("Registered %s v%s (alias: champion)",
                        config.REGISTERED_MODEL_NAME, mv.version)
        except MlflowException as exc:
            logger.warning("Model registry unavailable, skipping registration: %s", exc)

    save_final_model(best, len(X_train), len(X_test))
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-register", action="store_true",
                        help="skip MLflow Model Registry registration")
    args = parser.parse_args()
    matplotlib.use("Agg")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    comparison = run(register=not args.no_register)
    cols = ["model"] + [f"cv_{m}_mean" for m in METRIC_NAMES] + ["test_roc_auc", "test_f1"]
    print(comparison[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
