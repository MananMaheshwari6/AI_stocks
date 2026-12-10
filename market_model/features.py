"""
Feature engineering for the NIFTY 50 market model.

Reads the cleaned OHLCV dataset (+ index, VIX, sector indices, constituents),
computes technical indicators per stock, and adds sector/market-relative
features. Output: one row per (stock, date) with all features, ready for
labeling and training.

Usage:
    python -m market_model.features
"""

import numpy as np
import pandas as pd
import ta  # technical analysis library — handles RSI/MACD/etc. correctly, no need to hand-roll formulas

from market_model import config
from market_model.price_fixes import fix_prices


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-stock technical indicators. df must be ONE ticker, sorted by date."""
    df = df.copy()

    # Returns (base feature; also what everything else derives from)
    df["return_1d"] = df["Close"].pct_change()

    # Moving averages (price relative to MA is more useful than raw MA)
    for window in [10, 20, 50]:
        ma = df["Close"].rolling(window).mean()
        df[f"close_to_ma{window}"] = df["Close"] / ma - 1

    # RSI
    df["rsi_14"] = ta.momentum.RSIIndicator(close=df["Close"], window=14).rsi()

    # MACD
    macd = ta.trend.MACD(close=df["Close"])
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_diff"] = macd.macd_diff()

    # Volatility — rolling std of returns, annualized
    df["volatility_21d"] = df["return_1d"].rolling(21).std() * (252 ** 0.5)

    # Momentum — simple N-day return
    for window in [5, 10, 20]:
        df[f"momentum_{window}d"] = df["Close"].pct_change(window)

    # Volume-based: on-balance volume, normalized by its own rolling mean
    # (raw OBV isn't comparable across stocks of very different sizes)
    obv = ta.volume.OnBalanceVolumeIndicator(close=df["Close"], volume=df["Volume"]).on_balance_volume()
    df["obv_norm"] = obv / obv.rolling(60).mean().abs()

    # ATR — average true range, volatility measure that uses High/Low too
    df["atr_14"] = ta.volatility.AverageTrueRange(
        high=df["High"], low=df["Low"], close=df["Close"], window=14
    ).average_true_range()

    return df


def build_features(ohlcv: pd.DataFrame, index: pd.DataFrame, vix: pd.DataFrame,
                   constituents: pd.DataFrame) -> pd.DataFrame:
    """All features, one row per (stock, date). Used for training AND live prediction."""
    ohlcv = fix_prices(ohlcv).sort_values(["ticker", "Date"])

    # --- Per-stock technical indicators ---
    featured = pd.concat(
        [add_technical_indicators(group) for _, group in ohlcv.groupby("ticker")],
        ignore_index=True,
    )

    # --- Market-wide features: NIFTY index return, India VIX level ---
    index = index.sort_values("Date").copy()
    index["nifty_return_1d"] = index["Close"].pct_change()
    featured = featured.merge(index[["Date", "nifty_return_1d"]], on="Date", how="left")
    featured = featured.merge(
        vix[["Date", "Close"]].rename(columns={"Close": "india_vix"}), on="Date", how="left"
    )

    # --- Stock relative to the market and to its sector ---
    featured["excess_return_vs_nifty"] = featured["return_1d"] - featured["nifty_return_1d"]
    sym_to_industry = dict(zip(constituents["Symbol"] + ".NS", constituents["Industry"]))
    featured["industry"] = featured["ticker"].map(sym_to_industry)
    # Wipro isn't in the current constituents file (it was removed); map it manually
    featured.loc[featured["ticker"] == "WIPRO.NS", "industry"] = "Information Technology"
    featured["sector_avg_return"] = (
        featured.groupby(["Date", "industry"])["return_1d"].transform("mean")
    )
    featured["excess_return_vs_sector"] = featured["return_1d"] - featured["sector_avg_return"]
    return featured


# The 19 inputs of model v1: no ticker identity, no raw price levels
V1_FEATURES = [
    "return_1d", "close_to_ma10", "close_to_ma20", "close_to_ma50",
    "rsi_14", "macd_norm", "macd_signal_norm", "macd_diff_norm",
    "volatility_21d", "momentum_5d", "momentum_10d", "momentum_20d",
    "obv_norm", "atr_norm", "nifty_return_1d", "india_vix",
    "excess_return_vs_nifty", "sector_avg_return", "excess_return_vs_sector",
]


def add_scale_free(df: pd.DataFrame) -> pd.DataFrame:
    """Divide the price-unit indicators by price so stocks are comparable."""
    df = df.replace([np.inf, -np.inf], np.nan)
    for name, source in {"macd_norm": "macd", "macd_signal_norm": "macd_signal",
                         "macd_diff_norm": "macd_diff", "atr_norm": "atr_14"}.items():
        df[name] = df[source] / df["Close"]
    return df


def load_raw() -> dict:
    """The saved training snapshot, in the form build_features() expects."""
    return {
        "ohlcv": pd.read_csv(config.OHLCV_FILE, parse_dates=["Date"]),
        "index": pd.read_csv(config.INDEX_FILE, parse_dates=["Date"]),
        "vix": pd.read_csv(config.VIX_FILE, parse_dates=["Date"]),
        "constituents": pd.read_csv(config.CONSTITUENTS_FILE),
    }


def main():
    featured = build_features(**load_raw())
    featured.to_csv(config.FEATURES_FILE, index=False)
    print(f"Saved {config.FEATURES_FILE}: {len(featured)} rows, {featured['ticker'].nunique()} tickers")

    # NaNs are expected only where rolling windows warm up, or index/VIX dates are missing
    nan_pct = featured.isna().mean().sort_values(ascending=False)
    print("\nNaN share per column:")
    print(nan_pct[nan_pct > 0])


if __name__ == "__main__":
    main()
