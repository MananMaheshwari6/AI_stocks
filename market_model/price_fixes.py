"""
Known errors in the Yahoo price data, corrected in one place.

The raw CSVs are never edited. Anything that reads stock prices should call
`fix_prices()` right after loading them, so features, labels and the simulator
all see the same corrected series.

1. Corporate actions Yahoo did not adjust for. Prices BEFORE the ex-date are
   multiplied by a factor (back-adjustment), which removes the fake one-day
   crash without deleting any rows.
   - TRENT: 3:2 share split, ex-date 2026-06-04. Yahoo adjusted history only
     back to 2026-01-01, leaving a fake -33% day there. Factor is exactly 2/3.
   - TMPV: demerger of the commercial-vehicle business, ex-date 2025-10-14.
     Holders received a share in the new company, so the -40% was not a loss.
     Factor = first open after the demerger / previous close. By construction
     this sets that one overnight move to zero.

2. Phantom sessions: dates where Yahoo repeats the previous close with zero
   volume for nearly every stock (exchange holidays, plus 2025-03-18, a real
   session whose prices are missing). Nothing could be traded at those prices.
"""

import pandas as pd

# factor=None means "measure it from the gap itself" (open / previous close)
CORPORATE_ACTIONS = [
    {"ticker": "TRENT.NS", "date": "2026-01-01", "factor": 2 / 3, "is_split": True},
    {"ticker": "TMPV.NS", "date": "2025-10-14", "factor": None, "is_split": False},
]
PRICE_COLUMNS = ["Open", "High", "Low", "Close"]
MIN_FAKE_GAP = 0.20            # a smaller gap means the data is already adjusted
PHANTOM_SHARE_OF_STOCKS = 0.5


def adjust_corporate_actions(df: pd.DataFrame) -> pd.DataFrame:
    """Back-adjust prices. Safe to run twice, or on data Yahoo has since fixed."""
    df = df.copy()
    for action in CORPORATE_ACTIONS:
        date = pd.Timestamp(action["date"])
        stock = df[df["ticker"] == action["ticker"]].sort_values("Date")
        before, after = stock[stock["Date"] < date], stock[stock["Date"] >= date]
        if before.empty or after.empty:
            continue

        ratio = after["Open"].iloc[0] / before["Close"].iloc[-1]
        if ratio > 1 - MIN_FAKE_GAP:
            continue  # no fake crash here: already adjusted

        factor = action["factor"] or ratio
        df.loc[before.index, PRICE_COLUMNS] *= factor
        if action["is_split"]:
            df["Volume"] = df["Volume"].astype(float)
            df.loc[before.index, "Volume"] /= factor
    return df


def phantom_sessions(df: pd.DataFrame) -> pd.DatetimeIndex:
    """Dates on which most stocks have zero volume and no price range."""
    no_trade = (df["Volume"] == 0) & (df["High"] == df["Low"])
    share = no_trade.groupby(df["Date"]).mean()
    return pd.DatetimeIndex(share[share > PHANTOM_SHARE_OF_STOCKS].index)


def drop_phantom_sessions(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the untraded rows on phantom dates (a stock that did trade is kept)."""
    no_trade = (df["Volume"] == 0) & (df["High"] == df["Low"])
    return df[~(no_trade & df["Date"].isin(phantom_sessions(df)))].copy()


def fix_prices(df: pd.DataFrame) -> pd.DataFrame:
    return adjust_corporate_actions(drop_phantom_sessions(df))
