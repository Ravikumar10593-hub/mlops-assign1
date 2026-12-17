"""Central project configuration: paths, dataset schema and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "raw" / "heart_cleveland_raw.csv"
CLEAN_CSV = DATA_DIR / "processed" / "heart_clean.csv"

MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "heart_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

UCI_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)

# Column order of the original UCI "processed.cleveland.data" file (no header).
RAW_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]
TARGET = "target"

NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CATEGORICAL_FEATURES = ["cp", "restecg", "slope", "thal"]
BINARY_FEATURES = ["sex", "fbs", "exang"]
INPUT_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES

# Engineered by heartrisk.features.ClinicalFeatureAdder
ENGINEERED_NUMERIC = ["hr_achieved_pct"]
ENGINEERED_BINARY = ["high_chol"]

# Seed derived from the student ID (2025aa05746) for reproducibility.
RANDOM_STATE = 5746
TEST_SIZE = 0.2
CV_FOLDS = 5

EXPERIMENT_NAME = "heart-disease-2025aa05746"
REGISTERED_MODEL_NAME = "heart-disease-classifier"
