"""The frozen model must be unmodified and must reproduce its own predictions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from freeze_model import sha256

ROOT = Path(__file__).parents[1]
V1 = ROOT / "models" / "market_v1"
MANIFEST = json.loads((V1 / "manifest.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", MANIFEST["sha256"])
def test_file_is_unmodified(name):
    assert sha256(V1 / name) == MANIFEST["sha256"][name]


def test_predictions_are_out_of_sample_only():
    dates = pd.read_csv(V1 / "test_predictions.csv", parse_dates=["Date"])["Date"]
    assert dates.min() >= pd.Timestamp(MANIFEST["split"]["test_start"])


def test_model_reproduces_saved_predictions():
    df = pd.read_csv(ROOT / "data/final/nifty50_features_labeled.csv", parse_dates=["Date"])
    for col, source in {"macd_norm": "macd", "macd_signal_norm": "macd_signal",
                        "macd_diff_norm": "macd_diff", "atr_norm": "atr_14"}.items():
        df[col] = df[source] / df["Close"]
    saved = pd.read_csv(V1 / "test_predictions.csv", parse_dates=["Date"])
    rows = saved.merge(df, on=["Date", "ticker"], validate="one_to_one")
    assert len(rows) == len(saved)

    model = XGBClassifier()
    model.load_model(V1 / "model.json")
    X = rows[MANIFEST["features"]].replace([np.inf, -np.inf], np.nan)
    np.testing.assert_allclose(model.predict_proba(X), rows[["p_sell", "p_hold", "p_buy"]], atol=1e-5)
