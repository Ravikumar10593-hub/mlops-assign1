"""Evaluation plots used for MLflow artifacts and the report."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (auc, confusion_matrix, precision_recall_curve,
                             roc_curve)

PALETTE = {"healthy": "#1f6f8b", "disease": "#c8553d", "accent": "#99b898"}


def confusion_matrix_figure(y_true, y_pred, title: str):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["No disease", "Disease"],
                yticklabels=["No disease", "Disease"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def roc_figure(y_true, y_proba, title: str):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(fpr, tpr, color=PALETTE["disease"], lw=2, label=f"AUC = {auc(fpr, tpr):.3f}")
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def pr_figure(y_true, y_proba, title: str):
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(recall, precision, color=PALETTE["healthy"], lw=2,
            label=f"PR-AUC = {auc(recall, precision):.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="lower left")
    fig.tight_layout()
    return fig


def importance_figure(pipeline, feature_names, title: str, top: int = 15):
    """Coefficients (linear) or impurity importances (trees); None otherwise."""
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        values, label = clf.feature_importances_, "Importance"
    elif hasattr(clf, "coef_"):
        values, label = clf.coef_.ravel(), "Coefficient (standardised)"
    else:
        return None
    s = pd.Series(values, index=feature_names)
    s = s.reindex(s.abs().sort_values(ascending=False).index)[:top][::-1]
    colors = [PALETTE["disease"] if v > 0 else PALETTE["healthy"] for v in s]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(s.index, s.values, color=colors)
    ax.set_xlabel(label)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def roc_comparison_figure(curves: dict):
    """curves: {model_name: (y_true, y_proba)}"""
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (y_true, y_proba) in curves.items():
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on hold-out test set")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def metric_comparison_figure(comparison: pd.DataFrame, prefix: str = "cv_"):
    cols = [c for c in comparison.columns if c.startswith(prefix) and c.endswith("_mean")]
    data = comparison.set_index("model")[cols]
    data.columns = [c[len(prefix):-len("_mean")] for c in cols]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    data.T.plot(kind="bar", ax=ax, width=0.8, colormap="viridis")
    ax.set_ylim(max(0.0, np.floor(data.values.min() * 10) / 10 - 0.1), 1.0)
    ax.set_ylabel("Score (5-fold CV mean)")
    ax.set_title("Cross-validated metrics by model")
    ax.legend(fontsize=8, loc="lower right")
    plt.setp(ax.get_xticklabels(), rotation=0)
    fig.tight_layout()
    return fig
