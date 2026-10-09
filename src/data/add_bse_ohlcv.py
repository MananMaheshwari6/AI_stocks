"""
Add BSE.NS to the existing clean OHLCV dataset (post Sept-2026 NIFTY 50 rejig).

Usage:
    python add_bse.py
"""

import pandas as pd
import yfinance as yf

CLEAN_FILE = "../../data/raw/nifty50_ohlcv_10y_clean.csv"
YEARS_BACK = 10
NEW_TICKER = "BSE.NS"


def pull_ticker(ticker: str, years_back: int) -> pd.DataFrame:
    df = yf.download(ticker, period=f"{years_back}y", interval="1d",
                      auto_adjust=True, progress=False)
    if df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    df["ticker"] = ticker
    return df


def main():
    existing = pd.read_csv(CLEAN_FILE, parse_dates=["Date"])

    if NEW_TICKER in existing["ticker"].unique():
        print(f"{NEW_TICKER} is already in {CLEAN_FILE} — nothing to do.")
        return

    print(f"Pulling {NEW_TICKER}...")
    bse = pull_ticker(NEW_TICKER, YEARS_BACK)
    if bse.empty:
        print(f"[FAILED] Could not pull {NEW_TICKER}")
        return

    combined = pd.concat([existing, bse], ignore_index=True)
    combined = combined.sort_values(["ticker", "Date"]).reset_index(drop=True)
    combined.to_csv(CLEAN_FILE, index=False)

    print(f"Added {len(bse)} rows for {NEW_TICKER}.")
    print(f"{CLEAN_FILE} now has {combined['ticker'].nunique()} tickers, {len(combined)} total rows.")
    print(f"{NEW_TICKER} history: {bse['Date'].min().date()} to {bse['Date'].max().date()} "
          f"({len(bse)} rows)")


if __name__ == "__main__":
    main()