import numpy as np
import pandas as pd
import pytest

from heartrisk import config
from heartrisk.data import clean, load_raw, missing_report, validate_schema


def test_load_raw_parses_question_marks_as_missing(tmp_path):
    path = tmp_path / "raw.csv"
    path.write_text(",".join(config.RAW_COLUMNS) + "\n"
                    "63,1,1,145,233,1,2,150,0,2.3,3,?,6,0\n"
                    "67,1,4,160,286,0,2,108,1,1.5,2,3,?,2\n")
    df = load_raw(path)
    assert df.shape == (2, 14)
    assert df["ca"].isna().sum() == 1
    assert df["thal"].isna().sum() == 1


def test_clean_creates_binary_target_and_drops_num(raw_df):
    out = clean(raw_df)
    assert config.TARGET in out.columns
    assert "num" not in out.columns
    assert set(out[config.TARGET].unique()) <= {0, 1}
    assert (out[config.TARGET] == (raw_df["num"] > 0).astype(int)).all()


def test_clean_removes_duplicates(raw_df):
    doubled = pd.concat([raw_df, raw_df.head(5)], ignore_index=True)
    assert len(clean(doubled)) == len(clean(raw_df))


def test_clean_flags_impossible_values_as_missing(raw_df):
    raw_df.loc[0, "chol"] = 0
    raw_df.loc[1, "thal"] = 5  # not a valid code
    out = clean(raw_df)
    assert np.isnan(out.loc[0, "chol"])
    assert np.isnan(out.loc[1, "thal"])


def test_clean_keeps_missing_for_pipeline_imputation(raw_df):
    out = clean(raw_df)
    assert out["ca"].isna().sum() == 2
    assert out["thal"].isna().sum() == 1


def test_validate_schema_raises_on_missing_column(raw_df):
    with pytest.raises(ValueError, match="chol"):
        validate_schema(raw_df.drop(columns=["chol"]))


def test_missing_report(clean_df):
    rep = missing_report(clean_df)
    assert rep.loc["ca", "missing"] == 2
    assert rep["pct"].between(0, 100).all()
