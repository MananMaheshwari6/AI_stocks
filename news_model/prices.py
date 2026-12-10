"""
Join headlines to what the stock did afterwards.

The news has a date but no time, so a headline dated D is assumed to be known
only after D's close. The first price that can be traded on it is the OPEN of
the next session, also when D is a weekend or holiday.
"""

import numpy as np
import pandas as pd

from market_model.config import PROCESSED

AFTER = {"next_day": 1, "next_5_days": 5}


def stock_returns() -> pd.DataFrame:
    """
    Per stock and session, returns minus the average of all stocks:
    same_day (close to close), and next_day / next_5_days measured from the NEXT session's open.
    """
    p = pd.read_csv(PROCESSED / "nifty50_features.csv", parse_dates=["Date"],
                    usecols=["Date", "ticker", "Open", "Close", "return_1d", "volatility_21d"])
    p = p.assign(symbol=p["ticker"].str.removesuffix(".NS")).sort_values(["symbol", "Date"], ignore_index=True)
    stock = p.groupby("symbol")
    p["same_day"] = p["return_1d"]
    for name, days in AFTER.items():
        p[name] = stock["Close"].shift(-days) / stock["Open"].shift(-1) - 1
    for name in ["same_day", *AFTER]:
        p[name] -= p.groupby("Date")[name].transform("mean")
    return p[["Date", "symbol", "volatility_21d", "same_day", *AFTER]]


def attach(news: pd.DataFrame, returns: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Add `session` (last session on or before the headline's date) and that row's returns.
    `same_day` is kept only when the headline was published on a trading day.
    """
    returns = stock_returns() if returns is None else returns
    out = pd.merge_asof(news.sort_values("date"), returns.rename(columns={"Date": "session"}).sort_values("session"),
                        left_on="date", right_on="session", by="symbol", direction="backward",
                        tolerance=pd.Timedelta(days=7))
    out.loc[out["session"] != out["date"], "same_day"] = np.nan
    return out


def per_stock_session(news: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Average the headlines of one stock and session, so a busy day counts once."""
    keep = {c: "first" for c in ["volatility_21d", "same_day", *AFTER] if c in news}
    table = news.groupby(["session", "symbol"]).agg({**{c: "mean" for c in columns}, **keep})
    table["headlines"] = news.groupby(["session", "symbol"]).size()
    return table.reset_index()
