"""Exploratory data analysis figures.

Usage:
    python -m heartrisk.eda      # writes all figures to reports/figures/
The notebook notebooks/01_eda.ipynb calls the same functions interactively.
"""
import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from heartrisk import config
from heartrisk.data import load_clean, load_raw
from heartrisk.plots import PALETTE

logger = logging.getLogger(__name__)

TARGET_PALETTE = {0: PALETTE["healthy"], 1: PALETTE["disease"]}
TARGET_NAMES = {0: "No disease", 1: "Disease"}
FEATURE_LABELS = {
    "age": "Age (years)", "trestbps": "Resting BP (mm Hg)", "chol": "Cholesterol (mg/dl)",
    "thalach": "Max heart rate", "oldpeak": "ST depression", "ca": "# major vessels",
    "cp": "Chest pain type", "restecg": "Resting ECG", "slope": "ST slope",
    "thal": "Thalassemia", "sex": "Sex (1=male)", "fbs": "Fasting sugar >120",
    "exang": "Exercise angina",
}


def _save(fig, name: str, save: bool):
    if save:
        config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(config.FIGURES_DIR / name, dpi=150, bbox_inches="tight")
    return fig


def _labelled(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["diagnosis"] = out[config.TARGET].map(TARGET_NAMES)
    return out


def missing_values(raw: pd.DataFrame, save: bool = True):
    counts = raw.isna().sum()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [1, 2]})
    counts.sort_values().plot.barh(ax=axes[0], color=PALETTE["disease"])
    axes[0].set_title("Missing values per column (raw)")
    axes[0].set_xlabel("count")
    for i, v in enumerate(counts.sort_values()):
        if v:
            axes[0].text(v + 0.1, i, str(v), va="center")
    sns.heatmap(raw.isna().T, cbar=False, cmap=["#eeeeee", PALETTE["disease"]], ax=axes[1])
    axes[1].set_title("Missingness map (rows = columns, red = missing)")
    axes[1].set_xlabel("record index")
    fig.tight_layout()
    return _save(fig, "eda_missing_values.png", save)


def class_balance(df: pd.DataFrame, save: bool = True):
    d = _labelled(df)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    order = ["No disease", "Disease"]
    colors = [PALETTE["healthy"], PALETTE["disease"]]
    counts = d["diagnosis"].value_counts().reindex(order)
    axes[0].bar(order, counts.values, color=colors)
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 2, f"{v} ({v / len(d):.0%})", ha="center")
    axes[0].set_title("Target class balance")
    axes[0].set_ylabel("patients")
    pd.crosstab(d["sex"].map({0: "Female", 1: "Male"}), d["diagnosis"])[order].plot.bar(
        ax=axes[1], color=colors, rot=0)
    axes[1].set_title("Diagnosis by sex")
    axes[1].set_xlabel("")
    bins = pd.cut(d["age"], [28, 40, 50, 60, 70, 80])
    rate = d.groupby(bins, observed=True)[config.TARGET].mean()
    axes[2].plot(rate.index.astype(str), rate.values, marker="o", color=PALETTE["disease"])
    axes[2].set_ylim(0, 1)
    axes[2].set_title("Disease prevalence by age band")
    axes[2].set_ylabel("share with disease")
    fig.tight_layout()
    return _save(fig, "eda_class_balance.png", save)


def numeric_histograms(df: pd.DataFrame, save: bool = True):
    d = _labelled(df)
    feats = config.NUMERIC_FEATURES
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col in zip(axes.ravel(), feats):
        sns.histplot(d, x=col, hue="diagnosis", kde=col != "ca", stat="density",
                     common_norm=False, element="step", ax=ax,
                     palette={"No disease": PALETTE["healthy"], "Disease": PALETTE["disease"]},
                     discrete=col == "ca")
        ax.set_xlabel(FEATURE_LABELS[col])
    fig.suptitle("Numeric feature distributions by diagnosis", fontsize=14)
    fig.tight_layout()
    return _save(fig, "eda_numeric_histograms.png", save)


def categorical_rates(df: pd.DataFrame, save: bool = True):
    feats = config.CATEGORICAL_FEATURES + config.BINARY_FEATURES
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    overall = df[config.TARGET].mean()
    for ax, col in zip(axes.ravel(), feats + ["ca"]):
        g = df.groupby(col)[config.TARGET].agg(["mean", "size"])
        ax.bar(g.index.astype(int).astype(str), g["mean"], color=PALETTE["accent"],
               edgecolor="black")
        for i, (m, n) in enumerate(zip(g["mean"], g["size"])):
            ax.text(i, m + 0.02, f"n={n}", ha="center", fontsize=8)
        ax.axhline(overall, ls="--", color=PALETTE["disease"], lw=1)
        ax.set_ylim(0, 1.1)
        ax.set_title(FEATURE_LABELS[col])
        ax.set_ylabel("disease rate")
    fig.suptitle("Disease rate per category (dashed = overall prevalence)", fontsize=14)
    fig.tight_layout()
    return _save(fig, "eda_categorical_rates.png", save)


def correlation_heatmap(df: pd.DataFrame, save: bool = True):
    corr = df.corr(method="spearman")
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                vmin=-1, vmax=1, square=True, linewidths=0.5, ax=ax,
                annot_kws={"size": 8})
    ax.set_title("Spearman correlation matrix (incl. target)")
    fig.tight_layout()
    return _save(fig, "eda_correlation_heatmap.png", save)


def target_correlation(df: pd.DataFrame, save: bool = True):
    corr = df.corr(method="spearman")[config.TARGET].drop(config.TARGET).sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(corr.index, corr.values,
            color=[PALETTE["disease"] if v > 0 else PALETTE["healthy"] for v in corr])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title("Spearman correlation of each feature with the target")
    fig.tight_layout()
    return _save(fig, "eda_target_correlation.png", save)


def feature_relationships(df: pd.DataFrame, save: bool = True):
    d = _labelled(df)
    grid = sns.pairplot(d[["age", "thalach", "oldpeak", "chol", "diagnosis"]],
                        hue="diagnosis", corner=True, diag_kind="kde",
                        palette={"No disease": PALETTE["healthy"],
                                 "Disease": PALETTE["disease"]},
                        plot_kws={"alpha": 0.6, "s": 20})
    grid.figure.suptitle("Pairwise relationships of key numeric features", y=1.02)
    return _save(grid.figure, "eda_pairplot.png", save)


def boxplots(df: pd.DataFrame, save: bool = True):
    d = _labelled(df)
    feats = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    fig, axes = plt.subplots(1, len(feats), figsize=(17, 4))
    for ax, col in zip(axes, feats):
        sns.boxplot(d, x="diagnosis", y=col, hue="diagnosis", ax=ax, legend=False,
                    palette={"No disease": PALETTE["healthy"], "Disease": PALETTE["disease"]},
                    order=["No disease", "Disease"])
        ax.set_title(FEATURE_LABELS[col])
        ax.set_xlabel("")
        ax.set_ylabel("")
    fig.suptitle("Outliers and spread by diagnosis", fontsize=14)
    fig.tight_layout()
    return _save(fig, "eda_boxplots.png", save)


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(config.TARGET)[config.NUMERIC_FEATURES].mean().T.rename(
        columns=TARGET_NAMES).round(2)


def run_all() -> None:
    raw, df = load_raw(), load_clean()
    for fn, data in [(missing_values, raw), (class_balance, df), (numeric_histograms, df),
                     (categorical_rates, df), (correlation_heatmap, df),
                     (target_correlation, df), (feature_relationships, df), (boxplots, df)]:
        plt.close(fn(data))
        logger.info("Generated %s", fn.__name__)
    summary_table(df).to_csv(config.REPORTS_DIR / "eda_numeric_means_by_target.csv")


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_all()
