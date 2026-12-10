"""
Download recent prices for live prediction, up to the last COMPLETED session.

While the market is open, Yahoo's newest daily row is unfinished (its "close"
is just the latest trade). The model was trained on completed days only, so
that row is dropped until the session is over.

Usage:
    python -m market_model.fetch_live        # refresh the cache in data/live
"""

from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

from market_model import config

IST = ZoneInfo("Asia/Kolkata")
SESSION_FINAL = time(16, 0)   # close is 15:30; leave Yahoo time to settle
START = "2016-09-26"          # same start as training: obv_norm depends on it
COLUMNS = ["Date", "Close", "High", "Low", "Open", "Volume", "ticker"]


def last_expected_session(now: datetime) -> pd.Timestamp:
    """Latest weekday whose session has finished (holidays are not known here)."""
    day = now.date() if now.time() >= SESSION_FINAL else now.date() - timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return pd.Timestamp(day)


def completed_only(df: pd.DataFrame, now: datetime) -> pd.DataFrame:
    """Drop today's row unless today's session has finished (now is in IST)."""
    today = pd.Timestamp(now.date())
    last_allowed = today if now.time() >= SESSION_FINAL else today - pd.Timedelta(days=1)
    return df[df["Date"] <= last_allowed]


def download(tickers: list[str], now: datetime | None = None) -> pd.DataFrame:
    """Adjusted daily prices in long format: one row per (ticker, date)."""
    wide = yf.download(tickers, start=START, interval="1d", auto_adjust=True,
                       progress=False, group_by="ticker", threads=True)
    frames = [wide[t].dropna(subset=["Close"]).assign(ticker=t)
              for t in tickers if t in wide.columns.get_level_values(0)]
    if not frames:
        raise RuntimeError("Yahoo returned no prices; try again in a few minutes")
    df = pd.concat(frames).reset_index()
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None).dt.normalize()
    return completed_only(df[COLUMNS], now or datetime.now(IST)).reset_index(drop=True)


def universe() -> list[str]:
    return pd.read_csv(config.CONSTITUENTS_FILE)["yf_ticker"].tolist()


def fetch_market() -> dict:
    """Everything build_features() needs, freshly downloaded."""
    # Wipro left the NIFTY 50 but is still part of the IT sector average, as in training
    tickers = universe() + ["WIPRO.NS"]
    stocks = download(tickers)
    missing = sorted(set(tickers) - set(stocks["ticker"]))
    if missing:
        print(f"Warning: no data for {missing}")
    return {"ohlcv": stocks,
            "index": download([config.INDEX_TICKER]),
            "vix": download([config.VIX_TICKER]),
            "constituents": pd.read_csv(config.CONSTITUENTS_FILE)}


def save(market: dict):
    config.LIVE.mkdir(parents=True, exist_ok=True)
    for name in ("ohlcv", "index", "vix"):
        market[name].to_csv(config.LIVE / f"{name}.csv", index=False)


def load_cached() -> dict:
    market = {name: pd.read_csv(config.LIVE / f"{name}.csv", parse_dates=["Date"])
              for name in ("ohlcv", "index", "vix")}
    market["constituents"] = pd.read_csv(config.CONSTITUENTS_FILE)
    return market


if __name__ == "__main__":
    data = fetch_market()
    save(data)
    for key in ("ohlcv", "index", "vix"):
        print(f"{key}: {len(data[key])} rows, {data[key]['Date'].min().date()} to {data[key]['Date'].max().date()}")
