"""Turns prices and model v1 predictions into the daily bars the engine reads."""

from dataclasses import replace

import pandas as pd

from market_model import config
from market_model.features import V1_FEATURES, add_scale_free, build_features
from market_model.predict import P_COLS, load_model
from paper_trading.engine import Bar

# v1 was trained up to 2022 and stopped on 2023; earlier days would be flattering
FIRST_HONEST_DAY = config.TEST_START
MIN_STOCKS = 45     # fewer prices than this means the download for that day is incomplete


def scored_days(market: dict, since: str = FIRST_HONEST_DAY, model=None) -> pd.DataFrame:
    """Prices + predictions for every (stock, session) from `since`. Only past data is used per row."""
    model = model or load_model()
    df = add_scale_free(build_features(**market)).sort_values(["ticker", "Date"])
    df["last_close"] = df.groupby("ticker")["Close"].shift()
    df = df[(df["Date"] >= since) & df["ticker"].isin(set(market["constituents"]["yf_ticker"]))].copy()
    proba = model.predict_proba(df[V1_FEATURES])
    df[P_COLS] = proba
    df["signal"] = [config.CLASS_NAMES[k] for k in proba.argmax(1)]
    return df


def to_sessions(df: pd.DataFrame, min_stocks: int = MIN_STOCKS) -> dict[str, dict[str, Bar]]:
    """{date: {ticker: Bar}} in date order, skipping days with incomplete data."""
    df = df[(df[["Open", "Low", "Close"]] > 0).all(axis=1)]
    columns = ["ticker", "Open", "Low", "Close", "signal", "p_buy", "p_sell", "atr_norm", "industry", "last_close"]
    sessions = {}
    for date, day in df.groupby("Date"):
        if len(day) < min_stocks:
            continue
        sessions[str(date.date())] = {
            r[0]: Bar(open=float(r[1]), low=float(r[2]), close=float(r[3]), signal=r[4], p_buy=float(r[5]),
                      p_sell=float(r[6]), atr=0.0 if pd.isna(r[7]) else float(r[7]), sector=r[8],
                      last_close=None if pd.isna(r[9]) else float(r[9]))
            for r in day[columns].itertuples(index=False, name=None)}
    return sessions


def settled(sessions: dict[str, dict[str, Bar]]) -> dict[str, dict[str, Bar]]:
    """
    Leave out the newest session while stocks that traded the day before are
    still missing from it. An account processes each day once, so it should wait
    for the full data. It stops waiting as soon as a newer session exists.
    """
    dates = list(sessions)
    if len(dates) > 1 and set(sessions[dates[-2]]) - set(sessions[dates[-1]]):
        return {d: sessions[d] for d in dates[:-1]}
    return sessions


def with_calls(sessions: dict[str, dict[str, Bar]], calls: pd.DataFrame) -> dict[str, dict[str, Bar]]:
    """The same sessions, using the final calls from the prediction diary on the days it covers."""
    by_day = {date: day.set_index("ticker") for date, day in calls.groupby("date")}
    return {date: {t: replace(bar, signal=by_day[date].at[t, "final"], p_buy=by_day[date].at[t, "p_buy"],
                              p_sell=by_day[date].at[t, "p_sell"]) if t in by_day[date].index else bar
                   for t, bar in bars.items()} if date in by_day else bars
            for date, bars in sessions.items()}
