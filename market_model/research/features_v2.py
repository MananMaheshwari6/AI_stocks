"""Extra inputs tried for model v2. See README.md in this folder for the outcome."""

import numpy as np
import pandas as pd

from market_model.features import V1_FEATURES


def add_v2_features(df: pd.DataFrame, index: pd.DataFrame, vix: pd.DataFrame) -> pd.DataFrame:
    """
    Extra inputs tried for model v2. Every value uses only that day and earlier.

    Unlike obv_norm, none of them depends on where the price history starts, so
    live prediction needs about 14 months of prices instead of 10 years.
    """
    df = df.sort_values(["ticker", "Date"]).reset_index(drop=True)
    nifty = index.sort_values("Date").set_index("Date")["Close"]
    vix_close = vix.sort_values("Date").set_index("Date")["Close"]

    # --- Market state (last known value is carried over missing index/VIX dates) ---
    market = pd.DataFrame({
        "nifty_mom_5d": nifty.pct_change(5),
        "nifty_mom_20d": nifty.pct_change(20),
        "nifty_mom_60d": nifty.pct_change(60),
        "nifty_to_ma200": nifty / nifty.rolling(200).mean() - 1,
        "nifty_vol_21d": nifty.pct_change().rolling(21).std() * 252 ** 0.5,
    })
    vix_state = pd.DataFrame({
        "vix_filled": vix_close,
        "vix_chg_5d": vix_close.pct_change(5),
        "vix_to_mean60": vix_close / vix_close.rolling(60).mean() - 1,
    })
    dates = pd.DatetimeIndex(sorted(df["Date"].unique()), name="Date")
    state = pd.concat([market.reindex(dates, method="ffill", limit=5),
                       vix_state.reindex(dates, method="ffill", limit=5)], axis=1)
    df = df.merge(state.reset_index(), on="Date", how="left")

    # --- Per stock ---
    nifty_ret = nifty.pct_change()

    def per_stock(g: pd.DataFrame) -> pd.DataFrame:
        close, volume, ret = g["Close"], g["Volume"], g["return_1d"]
        previous = close.shift()
        day_range = (g["High"] - g["Low"]).where(lambda r: r > 0)
        market_ret = pd.Series(g["Date"].map(nifty_ret).to_numpy(), index=g.index)
        beta = (ret.rolling(60, min_periods=40).cov(market_ret)
                / market_ret.rolling(60, min_periods=40).var())
        return pd.DataFrame({
            "gap": g["Open"] / previous - 1,
            "intraday_return": close / g["Open"] - 1,
            "close_in_range": (close - g["Low"]) / day_range,
            "volume_ratio": volume / volume.rolling(20).mean(),
            "signed_volume_20d": (np.sign(ret) * volume).rolling(20).sum() / volume.rolling(20).sum(),
            "momentum_60d": close.pct_change(60),
            "momentum_120d": close.pct_change(120),
            "momentum_12m_skip1m": close.shift(21) / close.shift(250) - 1,
            "to_52w_high": close / close.rolling(250).max() - 1,
            "vol_ratio_5_60": ret.rolling(5).std() / ret.rolling(60).std(),
            "volatility_60d": ret.rolling(60).std() * 252 ** 0.5,
            "range_vol_10d": np.log(g["High"] / g["Low"]).rolling(10).mean(),
            "max_return_21d": ret.rolling(21).max(),
            "beta_60d": beta,
        }, index=g.index)

    extra = pd.concat([per_stock(g) for _, g in df.groupby("ticker")])
    df = df.join(extra)

    # --- Compared with the other stocks on the same day (0 = lowest, 1 = highest) ---
    by_day = df.groupby("Date")
    for col in ["return_1d", "momentum_5d", "momentum_20d", "momentum_60d",
                "momentum_12m_skip1m", "to_52w_high", "volatility_21d", "volume_ratio"]:
        df[f"rank_{col}"] = by_day[col].rank(pct=True)
    df["breadth_ma50"] = (df["close_to_ma50"] > 0).where(df["close_to_ma50"].notna()).astype(float)
    df["breadth_ma50"] = by_day["breadth_ma50"].transform("mean")
    return df.replace([np.inf, -np.inf], np.nan)


V2_FEATURES = [f for f in V1_FEATURES if f not in ("obv_norm", "india_vix")] + [
    "vix_filled", "vix_chg_5d", "vix_to_mean60",
    "nifty_mom_5d", "nifty_mom_20d", "nifty_mom_60d", "nifty_to_ma200", "nifty_vol_21d",
    "gap", "intraday_return", "close_in_range", "volume_ratio", "signed_volume_20d",
    "momentum_60d", "momentum_120d", "momentum_12m_skip1m", "to_52w_high",
    "vol_ratio_5_60", "volatility_60d", "range_vol_10d", "max_return_21d", "beta_60d",
    "rank_return_1d", "rank_momentum_5d", "rank_momentum_20d", "rank_momentum_60d",
    "rank_momentum_12m_skip1m", "rank_to_52w_high", "rank_volatility_21d",
    "rank_volume_ratio", "breadth_ma50",
]
