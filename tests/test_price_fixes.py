from pathlib import Path

import pandas as pd
import pytest

from market_model.price_fixes import PRICE_COLUMNS, fix_prices, phantom_sessions

RAW = Path(__file__).parents[1] / "data" / "raw" / "nifty50_ohlcv_10y_clean.csv"
FAKE_CRASHES = [("TRENT.NS", "2026-01-01"), ("TMPV.NS", "2025-10-14")]


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(RAW, parse_dates=["Date"]).sort_values(["ticker", "Date"])


@pytest.fixture(scope="module")
def fixed(raw):
    return fix_prices(raw)


def one_day_return(df, ticker, date):
    return df[df["ticker"] == ticker].set_index("Date")["Close"].pct_change()[date]


@pytest.mark.parametrize("ticker,date", FAKE_CRASHES)
def test_fake_crash_is_removed(raw, fixed, ticker, date):
    assert one_day_return(raw, ticker, date) < -0.30
    assert abs(one_day_return(fixed, ticker, date)) < 0.02


def test_no_row_is_lost_except_phantom_sessions(raw, fixed):
    lost = raw.loc[raw.index.difference(fixed.index)]
    assert set(lost["Date"]) == set(phantom_sessions(raw))
    assert (lost["Volume"] == 0).all()


def test_phantom_sessions_are_exactly_the_known_dates(raw, fixed):
    assert [str(d.date()) for d in phantom_sessions(raw)] == [
        "2025-03-18", "2026-01-15", "2026-05-01",
        "2026-05-28", "2026-06-26", "2026-09-14",
    ]
    assert phantom_sessions(fixed).empty


def test_other_returns_are_unchanged(raw, fixed):
    """Real crashes (Adani 2023, March 2020...) must survive the clean-up."""
    def returns(df):
        df = df[~df["Date"].isin(phantom_sessions(raw))]
        r = df.assign(r=df.groupby("ticker")["Close"].pct_change())
        return r.set_index(["ticker", "Date"])["r"]

    before, after = returns(raw), returns(fixed)
    changed = (before - after).abs() > 1e-9
    assert set(before[changed].index) == {(t, pd.Timestamp(d)) for t, d in FAKE_CRASHES}


def test_running_twice_changes_nothing(fixed):
    pd.testing.assert_frame_equal(fixed, fix_prices(fixed))


def test_prices_stay_consistent(fixed):
    body = fixed[["Open", "Close"]]
    assert (fixed["High"] >= body.max(axis=1) * 0.999).all()
    assert (fixed["Low"] <= body.min(axis=1) * 1.001).all()
    assert (fixed[PRICE_COLUMNS] > 0).all().all()
