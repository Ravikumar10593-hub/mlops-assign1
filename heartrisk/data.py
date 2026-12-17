"""Data acquisition and cleaning for the UCI Heart Disease (Cleveland) dataset.

Usage:
    python -m heartrisk.data            # download (if needed) + clean
    python -m heartrisk.data --force    # re-download raw file
"""
import argparse
import logging
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from heartrisk import config

logger = logging.getLogger(__name__)

# Values that are physiologically impossible and therefore treated as missing.
_NON_POSITIVE_AS_MISSING = ["trestbps", "chol", "thalach"]
_VALID_CODES = {
    "sex": {0, 1},
    "cp": {1, 2, 3, 4},
    "fbs": {0, 1},
    "restecg": {0, 1, 2},
    "exang": {0, 1},
    "slope": {1, 2, 3},
    "ca": {0, 1, 2, 3},
    "thal": {3, 6, 7},
}


def download_raw(url: str = config.UCI_URL, dest: Path = config.RAW_CSV,
                 force: bool = False, timeout: int = 60) -> Path:
    """Download the raw UCI file and store it as a CSV with a header row."""
    dest = Path(dest)
    if dest.exists() and not force:
        logger.info("Raw data already present at %s", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s", url)
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # nosec B310 - fixed https URL
        text = resp.read().decode("utf-8")
    rows = [line.strip() for line in text.splitlines() if line.strip()]
    dest.write_text(",".join(config.RAW_COLUMNS) + "\n" + "\n".join(rows) + "\n",
                    encoding="utf-8")
    logger.info("Saved %d rows to %s", len(rows), dest)
    return dest


def load_raw(path: Path = config.RAW_CSV) -> pd.DataFrame:
    """Load the raw CSV; the UCI file encodes missing values as '?'."""
    return pd.read_csv(path, na_values=["?"])


def validate_schema(df: pd.DataFrame, required=None) -> None:
    required = list(required or config.RAW_COLUMNS)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy with a binary ``target`` column.

    Missing feature values are intentionally *kept* (as NaN) so that imputation
    happens inside the sklearn pipeline and is reproduced at inference time.
    """
    validate_schema(df)
    out = df.copy()
    for col in config.RAW_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.dropna(subset=["num"]).drop_duplicates().reset_index(drop=True)

    for col in _NON_POSITIVE_AS_MISSING:
        out.loc[out[col] <= 0, col] = np.nan
    for col, codes in _VALID_CODES.items():
        out.loc[~out[col].isin(codes) & out[col].notna(), col] = np.nan

    # 0 = no disease, 1..4 = increasing severity -> presence/absence.
    out[config.TARGET] = (out["num"] > 0).astype(int)
    out = out.drop(columns=["num"])

    for col in config.CATEGORICAL_FEATURES + config.BINARY_FEATURES:
        if out[col].notna().all():
            out[col] = out[col].astype(int)
    return out


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    counts = df.isna().sum()
    return (pd.DataFrame({"missing": counts, "pct": (counts / len(df) * 100).round(2)})
            .sort_values("missing", ascending=False))


def load_clean(path: Path = config.CLEAN_CSV) -> pd.DataFrame:
    """Load the processed dataset, building it from the raw file if needed."""
    path = Path(path)
    if not path.exists():
        prepare()
    return pd.read_csv(path)


def prepare(force: bool = False) -> pd.DataFrame:
    download_raw(force=force)
    df = clean(load_raw())
    config.CLEAN_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.CLEAN_CSV, index=False)
    logger.info("Clean dataset: %d rows x %d cols -> %s", *df.shape, config.CLEAN_CSV)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="re-download the raw file")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    df = prepare(force=args.force)
    print(missing_report(df).query("missing > 0"))
    print(df[config.TARGET].value_counts().rename("class_count"))


if __name__ == "__main__":
    main()
