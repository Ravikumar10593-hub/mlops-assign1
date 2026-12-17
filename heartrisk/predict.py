"""Inference helpers shared by the API, notebooks and CLI.

Usage:
    python -m heartrisk.predict --input examples/sample_patients.json
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from heartrisk import config

LABELS = {0: "no_disease", 1: "disease"}


def load_model(path=None):
    return joblib.load(Path(path or config.MODEL_PATH))


def load_metadata(path=None) -> dict:
    path = Path(path or config.METADATA_PATH)
    return json.loads(path.read_text()) if path.exists() else {}


def risk_band(probability: float) -> str:
    if probability < 0.3:
        return "low"
    if probability < 0.6:
        return "moderate"
    return "high"


def predict_records(model, records: list, threshold: float = 0.5) -> list:
    """Predict for a list of raw patient dicts (keys = config.INPUT_FEATURES)."""
    frame = pd.DataFrame.from_records(records, columns=config.INPUT_FEATURES).astype(float)
    proba = model.predict_proba(frame)[:, 1]
    results = []
    for p in proba:
        pred = int(p >= threshold)
        results.append({
            "prediction": pred,
            "label": LABELS[pred],
            "probability_disease": round(float(p), 4),
            "confidence": round(float(p if pred else 1 - p), 4),
            "risk_band": risk_band(float(p)),
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default=str(config.ROOT / "examples" / "sample_patients.json"))
    parser.add_argument("--model", default=str(config.MODEL_PATH))
    args = parser.parse_args()
    payload = json.loads(Path(args.input).read_text())
    records = payload if isinstance(payload, list) else [payload]
    for rec, res in zip(records, predict_records(load_model(args.model), records)):
        print(json.dumps({"input": rec, "output": res}))


if __name__ == "__main__":
    main()
