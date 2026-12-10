from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from market_model.features import V1_FEATURES, add_scale_free, build_features, load_raw
from market_model.fetch_live import IST, completed_only
from market_model.predict import P_COLS, explain, load_model, predict_latest


@pytest.fixture(scope="module")
def raw():
    market = load_raw()
    for name in ("ohlcv", "index", "vix"):
        market[name] = market[name][market[name]["Date"] <= "2026-09-23"]
    return market


def cut(market, date):
    return {k: v[v["Date"] <= date] if "Date" in v else v for k, v in market.items()}


@pytest.mark.parametrize("hour,last", [(11, "2026-12-09"), (15, "2026-12-09"), (16, "2026-12-10")])
def test_unfinished_session_is_dropped(hour, last):
    df = pd.DataFrame({"Date": pd.to_datetime(["2026-12-09", "2026-12-10"])})
    kept = completed_only(df, datetime(2026, 12, 10, hour, 30, tzinfo=IST))
    assert kept["Date"].max() == pd.Timestamp(last)


@pytest.mark.parametrize("date", ["2024-06-04", "2025-10-13", "2026-03-10"])
def test_features_do_not_change_when_future_data_is_removed(raw, date):
    """If this fails, some feature can see the future."""
    def on_day(market):
        df = add_scale_free(build_features(**market))
        return df[df["Date"] == date].set_index("ticker")[V1_FEATURES].sort_index()

    pd.testing.assert_frame_equal(on_day(raw), on_day(cut(raw, date)), rtol=1e-9)


def test_live_path_matches_the_frozen_predictions(raw):
    date = "2026-09-10"
    live = predict_latest(cut(raw, date)).set_index("ticker")
    saved = pd.read_csv("models/market_v1/test_predictions.csv")
    saved = saved[saved["Date"] == date].set_index("ticker").loc[live.index]
    np.testing.assert_allclose(live[P_COLS], saved[P_COLS], atol=1e-5)


def test_shap_reasons_add_up_to_the_prediction(raw):
    model, rows = load_model(), predict_latest(raw)
    contributions = explain(model, rows[V1_FEATURES]).sum(axis=2)
    margins = np.log(model.predict_proba(rows[V1_FEATURES]))
    margins -= margins.mean(axis=1, keepdims=True)
    baseline = margins - contributions           # must be the same constant for every stock
    np.testing.assert_allclose(baseline, np.broadcast_to(baseline[0], baseline.shape), atol=1e-4)
