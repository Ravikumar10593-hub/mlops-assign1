"""Build a ~28 s silent, captioned walkthrough video of the pipeline.

    python scripts/make_video.py      # -> report/pipeline_walkthrough_2025aa05746.mp4

Slides are composed from real project artifacts (figures and screenshots).
"""
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from heartrisk import config  # noqa: E402

matplotlib.use("Agg")

FIG, SHOT = config.FIGURES_DIR, ROOT / "screenshots"
OUT = ROOT / "report" / "pipeline_walkthrough_2025aa05746.mp4"
FPS, W, H = 12, 1280, 720
NAVY, ACCENT = "#1f3a5f", "#c8553d"

SLIDES = [
    # (seconds, step label, caption, image path or None)
    (2.5, "", "Heart Disease Risk Prediction\nEnd-to-End MLOps Pipeline\n\n"
              "Ravi Kumar  |  2025aa05746  |  MLOps Assignment 01", None),
    (3.5, "Architecture", "UCI data -> cleaning -> EDA -> tuned models tracked in MLflow -> "
                          "FastAPI in Docker -> Kubernetes -> Prometheus/Grafana",
     FIG / "architecture.png"),
    (3.0, "1  Data & EDA", "303 patients, 13 features, 46% positive; thal, ca, cp and exang "
                           "are the strongest signals", FIG / "eda_categorical_rates.png"),
    (3.0, "2  Modelling", "LogReg, RF, XGBoost, SVM tuned with 5-fold CV inside one sklearn "
                          "Pipeline (impute, encode, scale)", FIG / "model_cv_metrics.png"),
    (3.0, "3  Experiment tracking", "MLflow logs params, CV + test metrics, plots, models and "
                                    "every tuning trial as a nested run",
     SHOT / "mlflow_experiments.png"),
    (2.5, "4  Model registry", "Champion SVM (CV ROC-AUC 0.906, test 0.909) registered with "
                               "alias 'champion'", SHOT / "mlflow_registry.png"),
    (3.0, "5  Serving API", "FastAPI /predict: validated JSON in -> prediction, probability, "
                            "confidence, risk band", SHOT / "swagger_ui.png"),
    (3.0, "6  Tests & CI/CD", "flake8 + 36 pytest tests; GitHub Actions: lint -> test -> train "
                              "-> docker -> kind deploy -> GHCR", SHOT / "tests_local.png"),
    (2.5, "7  Monitoring", "JSON request logs + Prometheus metrics (latency, errors, risk mix, "
                           "input drift) -> Grafana", SHOT / "api_metrics.png"),
    (2.0, "", "Reproducible  |  Tested  |  Containerised  |  Monitored\n\n"
              "See README.md to run every step", None),
]


def render_slide(label: str, caption: str, image) -> np.ndarray:
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor="white")
    if image is None:
        fig.patch.set_facecolor(NAVY)
        fig.text(0.5, 0.5, caption, ha="center", va="center", color="white",
                 fontsize=30, weight="bold", linespacing=1.4)
    else:
        fig.add_artist(plt.Rectangle((0, 0.88), 1, 0.12, color=NAVY, transform=fig.transFigure))
        fig.text(0.03, 0.94, label, color="white", fontsize=24, weight="bold", va="center")
        fig.text(0.97, 0.94, "Ravi Kumar | 2025aa05746", color="#cfd8e3", fontsize=12,
                 ha="right", va="center")
        ax = fig.add_axes([0.04, 0.13, 0.92, 0.73])
        ax.imshow(plt.imread(image))
        ax.axis("off")
        fig.add_artist(plt.Rectangle((0, 0), 1, 0.11, color="#f3f4f6", transform=fig.transFigure))
        fig.text(0.5, 0.055, caption, ha="center", va="center", fontsize=15, color="#222222",
                 wrap=True)
        fig.add_artist(plt.Rectangle((0, 0.11), 1, 0.006, color=ACCENT,
                                     transform=fig.transFigure))
    fig.canvas.draw()
    frame = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return frame


def main() -> None:
    frames = [(sec, render_slide(label, cap, img)) for sec, label, cap, img in SLIDES]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fade = int(FPS * 0.4)
    with imageio.get_writer(OUT, fps=FPS, codec="libx264", quality=8,
                            macro_block_size=16) as writer:
        for i, (sec, frame) in enumerate(frames):
            hold = int(sec * FPS) - (fade if i < len(frames) - 1 else 0)
            for _ in range(hold):
                writer.append_data(frame)
            if i < len(frames) - 1:
                nxt = frames[i + 1][1]
                for k in range(1, fade + 1):
                    a = k / (fade + 1)
                    writer.append_data((frame * (1 - a) + nxt * a).astype(np.uint8))
    total = sum(s for s, *_ in SLIDES)
    print(f"{OUT} ({total:.1f} s)")


if __name__ == "__main__":
    main()
