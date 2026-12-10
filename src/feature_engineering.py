"""
Feature engineering for the NIFTY 50 market model.

Reads the cleaned OHLCV dataset (+ index, VIX, sector indices, constituents),
computes technical indicators per stock, and adds sector/market-relative
features. Output: one row per (stock, date) with all features, ready for
labeling and training.

Usage:
    pip install ta pandas --break-system-packages
    python feature_engineering.py
"""

import pandas as pd
import ta  # technical analysis library — handles RSI/MACD/etc. correctly, no need to hand-roll formulas

from price_fixes import fix_prices

OHLCV_FILE = "../data/raw/nifty50_ohlcv_10y_clean.csv"
INDEX_FILE = "../data/raw/nifty50_index_10y_clean.csv"
VIX_FILE = "../data/raw/india_vix_10y_clean.csv"
SECTOR_FILE = "../data/raw/sector_indices_10y_clean.csv"
CONSTITUENTS_FILE = "../data/raw/nifty50_constituents_2026-10-01.csv"
OUTPUT_FILE = "../data/final/nifty50_features.csv"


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


def main():
    ohlcv = fix_prices(pd.read_csv(OHLCV_FILE, parse_dates=["Date"]))
    index = pd.read_csv(INDEX_FILE, parse_dates=["Date"])
    vix = pd.read_csv(VIX_FILE, parse_dates=["Date"])
    sectors = pd.read_csv(SECTOR_FILE, parse_dates=["Date"])
    constituents = pd.read_csv(CONSTITUENTS_FILE)

    ohlcv = ohlcv.sort_values(["ticker", "Date"])

    # --- Per-stock technical indicators ---
    print("Computing per-stock technical indicators...")
    featured = []
    for ticker, group in ohlcv.groupby("ticker"):
        featured.append(add_technical_indicators(group))
    featured = pd.concat(featured, ignore_index=True)

    # --- Market-wide feature: NIFTY index return ---
    index = index.sort_values("Date")
    index["nifty_return_1d"] = index["Close"].pct_change()
    featured = featured.merge(
        index[["Date", "nifty_return_1d"]], on="Date", how="left"
    )

    # --- Market-wide feature: India VIX level (volatility regime) ---
    vix = vix.sort_values("Date")
    featured = featured.merge(
        vix[["Date", "Close"]].rename(columns={"Close": "india_vix"}), on="Date", how="left"
    )

    # --- Stock-relative-to-market feature ---
    featured["excess_return_vs_nifty"] = featured["return_1d"] - featured["nifty_return_1d"]

    # --- Sector mapping + sector-relative return ---
    sym_to_industry = dict(zip(constituents["Symbol"] + ".NS", constituents["Industry"]))
    featured["industry"] = featured["ticker"].map(sym_to_industry)
    # Wipro isn't in the current constituents file (it was removed); map it manually
    featured.loc[featured["ticker"] == "WIPRO.NS", "industry"] = "Information Technology"

    sector_avg_return = featured.groupby(["Date", "industry"])["return_1d"].transform("mean")
    featured["sector_avg_return"] = sector_avg_return
    featured["excess_return_vs_sector"] = featured["return_1d"] - featured["sector_avg_return"]

    featured.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved {OUTPUT_FILE}: {len(featured)} rows, {featured['ticker'].nunique()} tickers")
    print(f"Columns: {list(featured.columns)}")

    # Quick sanity check — how much NaN (expected at the start of each stock's
    # series, since rolling windows need warm-up history)
    nan_pct = featured.isna().mean().sort_values(ascending=False)
    print("\nNaN % per column (expected to be non-zero only for rolling-window features):")
    print(nan_pct[nan_pct > 0])


if __name__ == "__main__":
    main()