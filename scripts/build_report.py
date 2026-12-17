"""Build the final assignment report (DOCX) from project artifacts.

    python scripts/build_report.py [--repo-url https://github.com/<user>/<repo>]

Pulls live numbers from data/processed, reports/model_comparison.csv and
models/model_metadata.json, embeds figures from reports/figures and any
screenshots found in screenshots/ (missing ones are shown as placeholders).
"""
import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from heartrisk import config  # noqa: E402

matplotlib.use("Agg")

SHOTS = ROOT / "screenshots"
OUT = ROOT / "report" / "MLOps_A01_Report_2025aa05746.docx"
NAVY = RGBColor(0x1F, 0x3A, 0x5F)

FEATURES = [
    ("age", "numeric", "Age in years"),
    ("sex", "binary", "1 = male, 0 = female"),
    ("cp", "categorical", "Chest pain: 1 typical, 2 atypical, 3 non-anginal, 4 asymptomatic"),
    ("trestbps", "numeric", "Resting blood pressure (mm Hg)"),
    ("chol", "numeric", "Serum cholesterol (mg/dl)"),
    ("fbs", "binary", "Fasting blood sugar > 120 mg/dl"),
    ("restecg", "categorical", "Resting ECG: 0 normal, 1 ST-T abnormality, 2 LV hypertrophy"),
    ("thalach", "numeric", "Maximum heart rate achieved"),
    ("exang", "binary", "Exercise-induced angina"),
    ("oldpeak", "numeric", "ST depression induced by exercise relative to rest"),
    ("slope", "categorical", "Slope of peak exercise ST segment (1 up, 2 flat, 3 down)"),
    ("ca", "numeric (ordinal)", "Number of major vessels coloured by fluoroscopy (0-3)"),
    ("thal", "categorical", "Thallium test: 3 normal, 6 fixed defect, 7 reversible defect"),
    ("num -> target", "label", "0 = no disease; 1-4 collapsed to 1 = disease present"),
]


# --------------------------------------------------------------------------- helpers
def heading(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    for r in h.runs:
        r.font.color.rgb = NAVY
    return h


def para(doc, text, bold_prefix=None, style=None):
    p = doc.add_paragraph(style=style)
    if bold_prefix:
        p.add_run(bold_prefix).bold = True
    p.add_run(text)
    return p


def bullets(doc, items):
    for it in items:
        if isinstance(it, tuple):
            para(doc, it[1], bold_prefix=it[0], style="List Bullet")
        else:
            doc.add_paragraph(it, style="List Bullet")


def table(doc, header, rows, widths=None, font=9):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ""
        cell.paragraphs[0].add_run(str(h)).bold = True
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = str(v)
    for row in t.rows:
        for i, cell in enumerate(row.cells):
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(font)
            if widths:
                cell.width = Cm(widths[i])
    doc.add_paragraph()
    return t


_FIG_NO = [0]


def _numbered(caption: str) -> str:
    _FIG_NO[0] += 1
    return f"Figure {_FIG_NO[0]} - " + re.sub(r"^Figure \d+ - ", "", caption)


def figure(doc, path, caption, width=15.5):
    path = Path(path)
    if not path.exists():
        return placeholder(doc, path.name, caption)
    caption = _numbered(caption)
    doc.add_picture(str(path), width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = doc.add_paragraph(caption)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.runs[0].italic = True
    cap.runs[0].font.size = Pt(9)


def placeholder(doc, name, caption):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(f"[Screenshot pending - save as screenshots/{name}]\n"
                  + re.sub(r"^Figure \d+ - ", "", caption))
    r.italic = True
    r.font.color.rgb = RGBColor(0xC0, 0x39, 0x2B)


def screenshot(doc, name, caption, width=15.5):
    for ext in ("", ".png", ".jpg", ".jpeg"):
        p = SHOTS / f"{Path(name).stem}{ext or Path(name).suffix}"
        if p.exists():
            return figure(doc, p, caption, width)
    return placeholder(doc, name, caption)


def code(doc, text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.name = "Consolas"
    r.font.size = Pt(8.5)
    p.paragraph_format.left_indent = Cm(0.5)


# --------------------------------------------------------------------------- diagram
def draw_architecture(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 6.2))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                    fc=color, ec="#333333", lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)

    def arrow(a, b, text=None):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12,
                                     color="#333333", lw=1.2))
        if text:
            ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.12, text, fontsize=7,
                    ha="center", color="#555555")

    data_c, ml_c, ops_c, mon_c = "#d6eaf8", "#d5f5e3", "#fdebd0", "#f5d5e6"
    ax.text(0.1, 5.95, "Development & training", fontsize=10, weight="bold")
    box(0.1, 4.6, 1.8, 1.0, "UCI repository\nprocessed.cleveland", data_c)
    box(2.4, 4.6, 1.8, 1.0, "heartrisk.data\nclean + validate", data_c)
    box(4.7, 4.6, 1.8, 1.0, "heartrisk.eda\nfigures", data_c)
    box(2.4, 3.0, 1.8, 1.1, "heartrisk.train\nGrid/RandomSearchCV\nLR | RF | XGB | SVM", ml_c)
    box(4.7, 3.0, 1.8, 1.1, "MLflow\nruns, metrics, plots\nmodel registry", ml_c)
    box(7.0, 3.0, 1.9, 1.1, "models/\nheart_model.joblib\n(sklearn Pipeline)", ml_c)
    arrow((1.9, 5.1), (2.4, 5.1), "download")
    arrow((4.2, 5.1), (4.7, 5.1))
    arrow((3.3, 4.6), (3.3, 4.1))
    arrow((4.2, 3.55), (4.7, 3.55), "log")
    arrow((6.5, 3.55), (7.0, 3.55), "champion")

    ax.text(0.1, 2.35, "CI/CD - GitHub Actions", fontsize=10, weight="bold")
    steps = ["flake8", "pytest", "train", "docker build\n+ smoke test", "kind deploy\n+ /predict",
             "push GHCR"]
    for i, s in enumerate(steps):
        box(0.1 + i * 1.5, 1.2, 1.25, 0.85, s, ops_c)
        if i:
            arrow((0.1 + i * 1.5 - 0.25, 1.62), (0.1 + i * 1.5, 1.62))

    ax.text(9.4, 5.95, "Serving & monitoring", fontsize=10, weight="bold")
    box(9.4, 4.5, 3.4, 1.15, "Kubernetes (Minikube / Docker Desktop)\nDeployment x2 + HPA\n"
        "Service: LoadBalancer | Ingress", ops_c)
    box(9.4, 3.0, 1.6, 1.1, "Docker image\nFastAPI + uvicorn\n/predict /metrics", ops_c)
    box(11.2, 3.0, 1.6, 1.1, "Prometheus\nscrape + alerts", mon_c)
    box(11.2, 1.2, 1.6, 1.0, "Grafana\ndashboard", mon_c)
    box(9.4, 1.2, 1.6, 1.0, "Client\nPOST /predict", "#eeeeee")
    arrow((8.9, 3.55), (9.4, 3.55), "COPY")
    arrow((10.2, 4.1), (10.2, 4.5))
    arrow((10.2, 2.2), (10.2, 3.0), "JSON")
    arrow((12.0, 4.5), (12.0, 4.1), "/metrics")
    arrow((12.0, 3.0), (12.0, 2.2))
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------- report
def build(repo_url: str, video_url: str) -> Path:
    df = pd.read_csv(config.CLEAN_CSV)
    raw = pd.read_csv(config.RAW_CSV, na_values=["?"])
    comp = pd.read_csv(config.REPORTS_DIR / "model_comparison.csv")
    meta = json.loads(config.METADATA_PATH.read_text())
    fig_dir = config.FIGURES_DIR
    arch = fig_dir / "architecture.png"
    draw_architecture(arch)

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(10.5)
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(2.2)
        s.top_margin = s.bottom_margin = Cm(2.0)

    # ---- title page
    for _ in range(5):
        doc.add_paragraph()
    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("Heart Disease Risk Prediction\nEnd-to-End MLOps Pipeline")
    r.bold = True
    r.font.size = Pt(24)
    r.font.color.rgb = NAVY
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.add_run("Machine Learning Operations (AIMLCZG523) - Assignment 01\n\n").font.size = Pt(13)
    info = sub.add_run(f"Ravi Kumar\nStudent ID: 2025aa05746\n\n{date.today():%d %B %Y}\n\n"
                       f"Repository: {repo_url}\nDemo video: {video_url}")
    info.font.size = Pt(12)
    doc.add_page_break()

    # ---- 1 overview
    best = meta["model_name"]
    tm, cvm = meta["test_metrics"], meta["cv_metrics"]
    heading(doc, "1. Project overview")
    para(doc, "The goal is to predict whether a patient has heart disease from 13 routinely "
              "collected clinical attributes, and to deliver the classifier as a reproducible, "
              "tested, containerised and monitored REST service. The work follows MLOps practice: "
              "every step from data download to deployment is scripted, version-controlled, "
              "tracked in MLflow and run automatically in a CI/CD pipeline.")
    bullets(doc, [
        ("Data: ", f"UCI Heart Disease - Cleveland subset ({len(df)} patients, 13 features, "
                   f"binary target, {df[config.TARGET].mean():.0%} positive)."),
        ("Models: ", "Logistic Regression, Random Forest, XGBoost and RBF-SVM, each tuned with "
                     "5-fold stratified cross-validation; every trial is tracked in MLflow."),
        ("Champion: ", f"{best} - CV ROC-AUC {cvm['cv_roc_auc_mean']:.3f} "
                       f"(+/- {cvm['cv_roc_auc_std']:.3f}); hold-out ROC-AUC "
                       f"{tm['test_roc_auc']:.3f}, accuracy {tm['test_accuracy']:.3f}, "
                       f"recall {tm['test_recall']:.3f}."),
        ("Serving: ", "FastAPI /predict (JSON in -> prediction, probability, confidence, "
                      "risk band) packaged in a non-root Docker image."),
        ("Ops: ", "GitHub Actions (lint -> test -> train -> docker -> kind deploy -> publish), "
                  "Kubernetes manifests (Deployment, LoadBalancer Service, Ingress, HPA), "
                  "Prometheus metrics + Grafana dashboard + structured JSON request logs."),
    ])

    heading(doc, "2. Architecture")
    figure(doc, arch, "Figure 1 - System architecture: training, CI/CD and serving/monitoring "
                      "planes", width=16.5)
    para(doc, "Design choices: a single sklearn Pipeline object carries feature engineering, "
              "imputation, encoding, scaling and the estimator, so the serving code never "
              "re-implements preprocessing (no training/serving skew). Library code lives in the "
              "heartrisk package and is shared by notebooks, CLI, tests, CI and the API. "
              "The API image only installs runtime dependencies (no MLflow / plotting), keeping "
              "it small, and runs one uvicorn worker per container - horizontal scaling is "
              "delegated to Kubernetes replicas and the HPA so Prometheus metrics stay "
              "per-process consistent.")

    # ---- 3 data
    heading(doc, "3. Data acquisition and cleaning")
    para(doc, "python -m heartrisk.data downloads processed.cleveland.data from the UCI "
              "repository (cached in data/raw/), adds the header and writes the cleaned dataset "
              "to data/processed/heart_clean.csv. Both files are committed for traceability.")
    table(doc, ["Feature", "Type", "Description"], FEATURES, widths=[2.8, 3.0, 10.5])
    miss = raw.isna().sum()
    miss = miss[miss > 0]
    bullets(doc, [
        "'?' markers parsed as missing: " + ", ".join(f"{k} = {v}" for k, v in miss.items())
        + f" rows (total {int(miss.sum())} cells, {raw.isna().any(axis=1).sum()} records).",
        "Exact duplicates removed; physiologically impossible values (BP, cholesterol, max "
        "HR <= 0) and invalid category codes converted to missing (none found in Cleveland, "
        "but the rule protects against corrupted future data).",
        "num (0-4) collapsed to the binary target (presence/absence).",
        "Missing values are not imputed in the file: median (numeric) / most-frequent "
        "(categorical) imputers are fitted inside the pipeline on training folds only, which "
        "avoids leakage and guarantees the same treatment at inference time (the API accepts "
        "null for ca/thal).",
    ])
    figure(doc, fig_dir / "eda_missing_values.png", "Figure 2 - Missing value analysis")

    # ---- 4 EDA
    heading(doc, "4. Exploratory data analysis")
    means = df.groupby(config.TARGET)[config.NUMERIC_FEATURES].mean()
    figure(doc, fig_dir / "eda_class_balance.png", "Figure 3 - Class balance, sex and age band")
    figure(doc, fig_dir / "eda_numeric_histograms.png",
           "Figure 4 - Numeric feature distributions by diagnosis")
    figure(doc, fig_dir / "eda_categorical_rates.png",
           "Figure 5 - Disease rate per category (dashed line = overall prevalence)")
    figure(doc, fig_dir / "eda_correlation_heatmap.png", "Figure 6 - Spearman correlation matrix",
           width=13)
    figure(doc, fig_dir / "eda_target_correlation.png",
           "Figure 7 - Feature correlation with the target", width=11)
    figure(doc, fig_dir / "eda_pairplot.png", "Figure 8 - Pairwise relationships", width=13)
    figure(doc, fig_dir / "eda_boxplots.png", "Figure 9 - Spread and outliers by diagnosis")
    heading(doc, "Key findings", 2)
    bullets(doc, [
        f"Classes are nearly balanced ({(df[config.TARGET] == 0).sum()} vs "
        f"{(df[config.TARGET] == 1).sum()}), so no resampling is needed; class_weight was "
        "still included in the search space and ROC-AUC used as the primary metric.",
        "Strongest signals: thal (reversible defect ~76% diseased), ca (risk rises "
        "monotonically with vessel count), asymptomatic chest pain cp=4 (~73% diseased) and "
        "exercise-induced angina (~77% vs ~31%).",
        f"Diseased patients reach a lower max heart rate (mean {means.loc[1, 'thalach']:.0f} vs "
        f"{means.loc[0, 'thalach']:.0f} bpm) and show more ST depression (oldpeak "
        f"{means.loc[1, 'oldpeak']:.2f} vs {means.loc[0, 'oldpeak']:.2f}) - the only "
        "negatively correlated feature is thalach.",
        "Cholesterol, resting BP and fasting sugar are weak discriminators on their own; one "
        "extreme cholesterol outlier (~564 mg/dl) is kept (plausible, and scaling / tree "
        "models are robust to it).",
        "Men are over-represented (68%) and have >2x the disease rate of women; prevalence "
        "peaks in the 60-70 age band.",
        "These observations motivated the engineered feature hr_achieved_pct = thalach / "
        "(220 - age), which normalises heart rate for age, and a high_chol flag "
        "(>= 240 mg/dl).",
    ])

    # ---- 5 modelling
    heading(doc, "5. Feature engineering and model development")
    bullets(doc, [
        ("ClinicalFeatureAdder: ", "custom sklearn transformer adding hr_achieved_pct and "
                                   "high_chol."),
        ("Numeric (7): ", "median imputation -> StandardScaler (age, trestbps, chol, thalach, "
                          "oldpeak, ca, hr_achieved_pct)."),
        ("Categorical (4): ", "most-frequent imputation -> One-Hot (handle_unknown='ignore') for "
                              "cp, restecg, slope, thal - nominal codes must not be treated as "
                              "ordered numbers."),
        ("Binary (4): ", "most-frequent imputation, passed through (sex, fbs, exang, high_chol)."),
        ("Split: ", f"stratified 80/20 hold-out (seed {config.RANDOM_STATE}, derived from the "
                    f"student ID) -> {meta['n_train']} train / {meta['n_test']} test."),
        ("Tuning: ", "5-fold StratifiedKFold on the training split; all five metrics scored "
                     "per fold; refit on ROC-AUC. GridSearchCV for compact spaces (LR, SVM), "
                     "RandomizedSearchCV with 30 draws for tree ensembles."),
        ("Selection rule: ", "highest mean CV ROC-AUC (threshold-independent and robust); the "
                             "test set is touched only once for the final estimate."),
    ])
    rows = []
    from heartrisk.models import get_candidates
    for c in get_candidates():
        space = "; ".join(f"{k.replace('clf__', '')}" for k in c.params)
        n = c.n_iter if c.search == "random" else int(pd.Series(
            [len(v) for v in c.params.values()]).prod())
        rows.append([c.name, c.search, n, space])
    table(doc, ["Model", "Search", "Trials", "Hyper-parameters searched"], rows,
          widths=[3.3, 2, 1.5, 9.5])

    heading(doc, "6. Model comparison and selection")
    rows = []
    for _, r in comp.iterrows():
        rows.append([r["model"],
                     f"{r['cv_accuracy_mean']:.3f}", f"{r['cv_precision_mean']:.3f}",
                     f"{r['cv_recall_mean']:.3f}", f"{r['cv_f1_mean']:.3f}",
                     f"{r['cv_roc_auc_mean']:.3f} +/- {r['cv_roc_auc_std']:.3f}",
                     f"{r['test_accuracy']:.3f}", f"{r['test_recall']:.3f}",
                     f"{r['test_roc_auc']:.3f}"])
    para(doc, "5-fold CV (training split) and hold-out test metrics, sorted by CV ROC-AUC:")
    table(doc, ["Model", "CV acc", "CV prec", "CV rec", "CV F1", "CV ROC-AUC", "Test acc",
                "Test rec", "Test AUC"], rows, font=8)
    figure(doc, fig_dir / "model_cv_metrics.png", "Figure 10 - Cross-validated metrics per model")
    figure(doc, fig_dir / "model_roc_comparison.png", "Figure 11 - ROC curves on the test set",
           width=12)
    para(doc, f"Selected model: {best}. Best hyper-parameters: "
              + ", ".join(f"{k}={v}" for k, v in meta["best_params"].items()) + ".")
    para(doc, "All four models land within a few points of each other - typical for this small, "
              "well-structured dataset, where much of the signal is linear in the one-hot "
              "encoded features. The gaps in mean CV ROC-AUC are smaller than one CV standard "
              "deviation, so the pre-registered rule (highest mean CV ROC-AUC) was applied "
              "mechanically rather than picking the best test score, which would leak test "
              "information into model selection. The runner-up models remain in MLflow and can "
              "be promoted through the registry if interpretability is preferred (e.g. Logistic "
              "Regression coefficients). Recall is reported explicitly because a missed disease "
              "case (false negative) is the costlier error in a screening context.")

    # ---- 7 MLflow
    heading(doc, "7. Experiment tracking (MLflow)")
    para(doc, f"Tracking store: SQLite backend (mlflow.db) + local artifact store (mlruns/), "
              f"experiment '{config.EXPERIMENT_NAME}'. For each model a parent run logs:")
    bullets(doc, [
        "Parameters: best hyper-parameters, search type, number of trials, CV folds, split "
        "size, random seed, train/test sizes; tags for author, student id and model family.",
        "Metrics: cv_<metric>_mean / _std for accuracy, precision, recall, F1, ROC-AUC and "
        "test_<metric> on the hold-out set.",
        "Artifacts: confusion matrix, ROC curve, precision-recall curve, feature importance / "
        "coefficients, classification report, full cv_results.csv, and the fitted pipeline in "
        "MLflow model format with signature and input example.",
        "Nested child runs: one per hyper-parameter trial with its params and CV scores - "
        "allowing the MLflow UI parallel-coordinates / compare views over the whole search.",
        f"A 'model-comparison' run stores the comparison table and plots; the champion is "
        f"registered as '{config.REGISTERED_MODEL_NAME}' with alias 'champion'.",
    ])
    screenshot(doc, "mlflow_experiments.png", "Figure 12 - MLflow experiment with runs per model")
    screenshot(doc, "mlflow_run_detail.png", "Champion run: tags, nested trial runs, registered "
                                             "model")
    screenshot(doc, "mlflow_metrics.png", "Champion run: logged CV and test metrics")
    screenshot(doc, "mlflow_artifacts.png", "Logged plots and model artifacts")
    screenshot(doc, "mlflow_compare.png", "MLflow run comparison of the four models")
    screenshot(doc, "mlflow_registry.png", "Figure 15 - Model registry (champion alias)")

    # ---- 8 packaging
    heading(doc, "8. Model packaging and reproducibility")
    bullets(doc, [
        "models/heart_model.joblib - the complete fitted Pipeline (feature engineering + "
        "preprocessing + classifier); models/model_metadata.json - params, metrics, MLflow "
        "run id, library versions, training timestamp.",
        "The same model is also stored in MLflow format (skops-serialised) inside the run and "
        "registry.",
        "requirements.txt pins every package used for training/tests; requirements-api.txt "
        "pins the minimal serving set with identical numpy/pandas/scikit-learn/xgboost "
        "versions so the pickle loads deterministically.",
        f"Fixed random seed ({config.RANDOM_STATE}) for splits, CV and estimators; data "
        "download script is idempotent. Re-running python -m heartrisk.data && "
        "python -m heartrisk.train from a clean environment reproduces the results.",
    ])

    # ---- 9 API & docker
    heading(doc, "9. API and containerisation")
    table(doc, ["Endpoint", "Purpose"], [
        ["POST /predict", "One patient (JSON) -> prediction, label, probability_disease, "
                          "confidence, risk_band, model name/version"],
        ["POST /predict/batch", "Up to 500 patients per call"],
        ["GET /health, /ready", "Liveness / readiness (ready only when model loaded)"],
        ["GET /model-info", "Metadata of the served model"],
        ["GET /metrics", "Prometheus exposition format"],
        ["GET /docs", "Swagger UI (OpenAPI)"],
    ], widths=[4, 12.3])
    para(doc, "Input validation (pydantic): value ranges for numeric fields, allowed codes for "
              "categorical fields, unknown fields rejected (HTTP 422), ca/thal optional. "
              "Every response carries an X-Request-ID header that is also written in the logs.")
    code(doc, 'curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" '
              '-d @examples/single_request.json\n'
              '{"prediction":1,"label":"disease","probability_disease":0.9842,"confidence":0.9842,'
              '"risk_band":"high","model_name":"' + best + '","model_version":"1.0.0"}')
    para(doc, "Dockerfile: python:3.11-slim, libgomp for XGBoost, runtime requirements only, "
              "code + model copied in, non-root user (uid 10001), HEALTHCHECK on /ready, "
              "uvicorn on port 8000.")
    screenshot(doc, "swagger_ui.png", "Swagger UI with a /predict call and response", width=11)
    screenshot(doc, "api_model_info.png", "/model-info endpoint: metadata of the served model")
    screenshot(doc, "docker_build_run.png", "Figure 17 - Docker build, run and /predict test")

    # ---- 10 CI/CD
    heading(doc, "10. CI/CD pipeline (GitHub Actions)")
    table(doc, ["Job", "What it does", "Artifacts"], [
        ["lint", "flake8 (max line 100, complexity 12) on package, API, tests, scripts",
         "flake8 report"],
        ["test", "pytest - 36 tests for cleaning, features, models, inference and API "
                 "(using synthetic data, no network)", "JUnit XML, coverage XML"],
        ["train", "download data, EDA figures, tune + track 4 models in MLflow, smoke-test the "
                  "saved model", "model, mlflow.db + mlruns, reports, train log"],
        ["docker", "build image, run container, test /health, /predict, a 422 validation "
                   "case and /metrics", "image tarball, container logs"],
        ["k8s-smoke", "create kind cluster, load image, apply k8s/, wait for rollout, call "
                      "/predict through the Service", "pod logs in job output"],
        ["publish", "main branch only: push image to GHCR", "ghcr.io image"],
    ], widths=[2.3, 9.5, 4.5])
    para(doc, "Jobs are chained with needs:, so the workflow stops at the first failing lint "
              "rule, test, training error or failed endpoint check, and the failing step's log "
              "is shown in the run summary.")
    screenshot(doc, "tests_local.png", "Local lint + unit-test run (same commands as CI)")
    screenshot(doc, "ci_pipeline.png", "Successful GitHub Actions workflow run")
    screenshot(doc, "ci_artifacts.png", "Figure 19 - Workflow artifacts")

    # ---- 11 deployment
    heading(doc, "11. Production deployment (Kubernetes)")
    bullets(doc, [
        "namespace.yaml - isolated heart-risk namespace.",
        "deployment.yaml - 2 replicas, rolling update with maxUnavailable 0, startup / "
        "readiness (/ready) / liveness (/health) probes, CPU/memory requests and limits, "
        "non-root, read-only root filesystem, dropped capabilities, Prometheus scrape "
        "annotations.",
        "service.yaml - type LoadBalancer, port 80 -> 8000 (Docker Desktop maps it to "
        "localhost; on Minikube via minikube tunnel).",
        "ingress.yaml - nginx Ingress for host heart-risk.local; hpa.yaml - CPU-based "
        "autoscaling 2-5 replicas.",
    ])
    code(doc, "minikube start\nminikube image build -t heart-risk-api:1.0.0 .\n"
              "kubectl apply -f k8s/namespace.yaml && kubectl apply -f k8s/\n"
              "kubectl -n heart-risk get pods,svc,ingress,hpa\nminikube tunnel\n"
              "curl -X POST http://<EXTERNAL-IP>/predict -H \"Content-Type: application/json\" "
              "-d @examples/single_request.json")
    screenshot(doc, "k8s_resources.png", "Figure 20 - Pods, Service and Ingress running")
    screenshot(doc, "k8s_predict.png", "Figure 21 - /predict through the LoadBalancer / Ingress")

    # ---- 12 monitoring
    heading(doc, "12. Monitoring and logging")
    bullets(doc, [
        "Structured JSON logs - one line per request (request_id, method, path, status, "
        "latency_ms, client) plus one per prediction (probability, class); stdout for "
        "kubectl logs and an optional rotating file (LOG_FILE).",
        "Prometheus metrics: heart_api_requests_total{method,endpoint,status}, "
        "heart_api_request_latency_seconds (histogram), heart_api_requests_in_progress, "
        "heart_api_predictions_total{label,risk_band}, heart_api_prediction_probability, "
        "heart_api_input_feature{feature} (data-drift watch) and heart_api_model_info.",
        "monitoring/docker-compose.yml starts API + Prometheus + Grafana; the Grafana "
        "datasource and dashboard are provisioned as code (uptime, RPS, error rate, latency "
        "percentiles, risk-band mix, mean predicted probability, input feature means).",
        "Alert rules: API down, 5xx rate > 5%, p95 latency > 500 ms, mean incoming age "
        "drifting > 10 years from the training mean.",
        "scripts/generate_traffic.py replays dataset rows with noise (and a share of invalid "
        "requests) to exercise the dashboard.",
    ])
    screenshot(doc, "api_metrics.png", "Prometheus metrics exposed by the API at /metrics after "
                                       "replaying test traffic")
    screenshot(doc, "prometheus_targets.png", "Prometheus target and query")
    screenshot(doc, "grafana_dashboard.png", "Figure 23 - Grafana monitoring dashboard")

    # ---- 13 setup
    heading(doc, "13. Setup and usage")
    code(doc, "conda create -n heart python=3.11 -y && conda activate heart\n"
              "pip install -r requirements.txt\n"
              "python -m heartrisk.data            # download + clean\n"
              "python -m heartrisk.eda             # EDA figures\n"
              "python -m heartrisk.train           # tune, track, register, export\n"
              "mlflow ui --backend-store-uri sqlite:///mlflow.db\n"
              "pytest --cov && flake8 heartrisk api tests scripts\n"
              "uvicorn api.main:app --port 8000    # http://localhost:8000/docs\n"
              "docker build -t heart-risk-api:1.0.0 . && "
              "docker run -p 8000:8000 heart-risk-api:1.0.0\n"
              "docker compose -f monitoring/docker-compose.yml up --build -d")

    heading(doc, "14. Conclusions and future work")
    para(doc, f"The project delivers a reproducible pipeline whose champion ({best}) reaches a "
              f"test ROC-AUC of {tm['test_roc_auc']:.3f}. The main lessons were that "
              "putting all preprocessing in one pipeline removes a whole class of serving bugs, "
              "and that logging nested trials makes the tuning process auditable. Next steps: "
              "probability calibration and a cost-sensitive decision threshold, validation on "
              "the Hungarian / Swiss / VA cohorts to test generalisation, statistical drift "
              "tests (PSI/KS) on logged requests, and automated retraining with promotion "
              "gates in the registry.")
    para(doc, repo_url, bold_prefix="Repository: ")
    para(doc, video_url, bold_prefix="Demo video: ")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    return OUT


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-url", default="https://github.com/Ravikumar10593-hub/mlops-assign1")
    ap.add_argument("--video-url", default="https://drive.google.com/file/d/"
                    "12C0pDzsD4BWbe46VK8V5WBh6nMRuuHpe/view?usp=sharing")
    args = ap.parse_args()
    print(build(args.repo_url, args.video_url))
