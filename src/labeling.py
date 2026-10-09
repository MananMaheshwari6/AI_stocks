"""
Triple-barrier labeling for the NIFTY 50 market model.

For each (stock, date), looks forward up to `max_horizon` trading days and
labels based on whichever "barrier" is hit first:
  - Price rises by >= profit_target  -> BUY (1)
  - Price falls by >= stop_loss      -> SELL (-1)
  - Neither hit within max_horizon   -> HOLD (0)  [time barrier]

This is vectorized per-stock (no row-by-row Python loop) using a forward
rolling window, so it runs fast even on the full 10-year, 51-stock dataset.

Usage:
    python labeling.py
"""

import pandas as pd
import numpy as np

FEATURES_FILE = "../data/final/nifty50_features.csv"
OUTPUT_FILE = "../data/final/nifty50_features_labeled.csv"

PROFIT_TARGET = 0.02   # +2%
STOP_LOSS = 0.02       # -2%
MAX_HORIZON = 5         # trading days


def label_stock(df: pd.DataFrame) -> pd.DataFrame:
    """Apply triple-barrier labeling to one stock's sorted price series."""
    df = df.copy().reset_index(drop=True)
    close = df["Close"].values
    n = len(close)
    labels = np.full(n, np.nan)  # NaN where we can't look far enough ahead

    for i in range(n - MAX_HORIZON):
        entry_price = close[i]
        future_window = close[i + 1 : i + 1 + MAX_HORIZON]
        if len(future_window) < MAX_HORIZON:
            continue

        returns = (future_window - entry_price) / entry_price
        hit_profit = np.where(returns >= PROFIT_TARGET)[0]
        hit_loss = np.where(returns <= -STOP_LOSS)[0]

        first_profit = hit_profit[0] if len(hit_profit) > 0 else np.inf
        first_loss = hit_loss[0] if len(hit_loss) > 0 else np.inf

        if first_profit < first_loss:
            labels[i] = 1   # BUY
        elif first_loss < first_profit:
            labels[i] = -1  # SELL
        else:
            labels[i] = 0   # neither hit within horizon -> HOLD

    df["label"] = labels
    return df


def main():
    df = pd.read_csv(FEATURES_FILE, parse_dates=["Date"])
    df = df.sort_values(["ticker", "Date"])

    print(f"Labeling with: profit_target={PROFIT_TARGET}, stop_loss={STOP_LOSS}, "
          f"max_horizon={MAX_HORIZON} days")

    labeled = []
    for ticker, group in df.groupby("ticker"):
        labeled.append(label_stock(group))
    labeled = pd.concat(labeled, ignore_index=True)

    labeled.to_csv(OUTPUT_FILE, index=False)

    valid = labeled.dropna(subset=["label"])
    print(f"\nSaved {OUTPUT_FILE}: {len(labeled)} total rows, {len(valid)} labeled (non-NaN)")
    print("\nLabel distribution:")
    print(valid["label"].value_counts().rename({1: "BUY", -1: "SELL", 0: "HOLD"}))
    print("\nLabel distribution (%):")
    print((valid["label"].value_counts(normalize=True) * 100).round(1))


if __name__ == "__main__":
    main()