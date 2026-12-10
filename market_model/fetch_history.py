"""
Phase 1 — OHLCV data pull for NIFTY 50 constituents (+ index + India VIX).

Reads tickers from the constituent config CSV (must have a 'yf_ticker' column),
pulls historical daily OHLCV via yfinance, and saves:
  - one combined CSV with all stocks (long format: date, ticker, OHLCV columns)
  - one CSV for the NIFTY 50 index itself
  - one CSV for India VIX
  - a summary printed to console flagging any ticker with unexpectedly short history

Usage:
    python -m market_model.fetch_history

One-off script: it rebuilds the training snapshot in data/raw. For current
prices use fetch_live.py instead.
"""

import pandas as pd
import yfinance as yf
import time

from market_model.config import RAW

# ---- Config ----
CONSTITUENTS_CSV = RAW / "nifty50_constituents_2026-09-23.csv"
OUTPUT_DIR = RAW
YEARS_BACK = 10
INDEX_TICKER = "^NSEI"       # NIFTY 50 index
VIX_TICKER = "^INDIAVIX"     # India VIX
MIN_EXPECTED_ROWS = 200 * (YEARS_BACK - 1)  # rough sanity floor; flags short-history stocks

# NSE sector indices — used for a cleaner "sector trend" feature than a DIY
# average of our own 50 stocks. Extend/trim this list as your sector feature
# design evolves.
SECTOR_INDEX_TICKERS = {
    "NIFTY_BANK": "^NSEBANK",
    "NIFTY_IT": "^CNXIT",
    "NIFTY_AUTO": "^CNXAUTO",
    "NIFTY_FMCG": "^CNXFMCG",
    "NIFTY_PHARMA": "^CNXPHARMA",
}

# A small set of NON-NIFTY-50 stocks, pulled the SAME way, kept completely
# separate from training. This is for the leave-stocks-out generalization
# test discussed earlier — does a model trained only on NIFTY 50 hold up on
# stocks it's never seen? Pick a mix: a couple of NIFTY Next 50 (liquid,
# "almost top 50") and a couple of genuinely smaller/less-covered names, so
# you can see generalization degrade gradually rather than as one cliff.
GENERALIZATION_TEST_TICKERS = [
    "DMART.NS",      # NIFTY Next 50 — liquid, large, just outside top 50
    "PIDILITIND.NS", # NIFTY Next 50 — liquid, large
    "PAGEIND.NS",    # smaller, less frequently covered by news
]

# NOTE on adjusted prices: auto_adjust=True below adjusts Open/High/Low/Close
# for stock splits and dividends. This matters a lot — an unadjusted split
# (e.g. 1:2) would show up as the price halving overnight, which would wreck
# every RSI/MACD/momentum calculation downstream with a fake crash signal.
# Do not turn this off without a specific reason.



def pull_ticker(ticker: str, years_back: int) -> pd.DataFrame:
    """Pull daily OHLCV for one ticker. Returns empty DataFrame on failure."""
    try:
        df = yf.download(
            ticker,
            period=f"{years_back}y",
            interval="1d",
            auto_adjust=True,
            progress=False,
        )
        if df.empty:
            return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.reset_index()
        df["ticker"] = ticker
        return df
    except Exception as e:
        print(f"  [FAILED] {ticker}: {e}")
        return pd.DataFrame()


def main():
    constituents = pd.read_csv(CONSTITUENTS_CSV)
    tickers = constituents["yf_ticker"].tolist()

    print(f"Pulling {len(tickers)} NIFTY 50 constituents, {YEARS_BACK}y history each...\n")

    all_data = []
    short_history = []

    for i, ticker in enumerate(tickers, 1):
        print(f"[{i}/{len(tickers)}] {ticker}")
        df = pull_ticker(ticker, YEARS_BACK)
        if df.empty:
            short_history.append((ticker, 0))
            continue
        if len(df) < MIN_EXPECTED_ROWS:
            short_history.append((ticker, len(df)))
        all_data.append(df)
        time.sleep(0.5)  # be polite to the API, avoid throttling

    combined = pd.concat(all_data, ignore_index=True)
    combined.to_csv(f"{OUTPUT_DIR}/nifty50_ohlcv_{YEARS_BACK}y.csv", index=False)
    print(f"\nSaved combined OHLCV: {OUTPUT_DIR}/nifty50_ohlcv_{YEARS_BACK}y.csv ({len(combined)} rows)")

    # Index and VIX
    print("\nPulling NIFTY 50 index and India VIX...")
    index_df = pull_ticker(INDEX_TICKER, YEARS_BACK)
    index_df.to_csv(f"{OUTPUT_DIR}/nifty50_index_{YEARS_BACK}y.csv", index=False)
    print(f"Saved: {OUTPUT_DIR}/nifty50_index_{YEARS_BACK}y.csv ({len(index_df)} rows)")

    vix_df = pull_ticker(VIX_TICKER, YEARS_BACK)
    vix_df.to_csv(f"{OUTPUT_DIR}/india_vix_{YEARS_BACK}y.csv", index=False)
    print(f"Saved: {OUTPUT_DIR}/india_vix_{YEARS_BACK}y.csv ({len(vix_df)} rows)")

    # Sector indices (for sector-trend feature)
    print("\nPulling sector indices...")
    sector_frames = []
    for name, ticker in SECTOR_INDEX_TICKERS.items():
        df = pull_ticker(ticker, YEARS_BACK)
        if not df.empty:
            df["sector_index_name"] = name
            sector_frames.append(df)
    if sector_frames:
        pd.concat(sector_frames, ignore_index=True).to_csv(
            f"{OUTPUT_DIR}/sector_indices_{YEARS_BACK}y.csv", index=False
        )
        print(f"Saved: {OUTPUT_DIR}/sector_indices_{YEARS_BACK}y.csv")

    # Held-out, non-NIFTY-50 stocks for later generalization testing.
    # Kept in a SEPARATE file — never mix this into training data.
    print("\nPulling held-out generalization test stocks (NOT for training)...")
    holdout_frames = []
    for ticker in GENERALIZATION_TEST_TICKERS:
        df = pull_ticker(ticker, YEARS_BACK)
        if not df.empty:
            holdout_frames.append(df)
    if holdout_frames:
        pd.concat(holdout_frames, ignore_index=True).to_csv(
            f"{OUTPUT_DIR}/generalization_test_stocks_{YEARS_BACK}y.csv", index=False
        )
        print(f"Saved: {OUTPUT_DIR}/generalization_test_stocks_{YEARS_BACK}y.csv "
              f"(HOLD OUT — do not train on this)")

    # Summary of short-history / failed tickers
    if short_history:
        print("\n--- Tickers with shorter-than-expected history (check before modeling) ---")
        for ticker, rows in short_history:
            print(f"  {ticker}: {rows} rows")
        print("Expected for TMPV, JIOFIN (recent demergers). Investigate any others.")
    else:
        print("\nAll tickers returned full expected history.")


if __name__ == "__main__":
    main()
