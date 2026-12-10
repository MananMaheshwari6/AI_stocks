"""Plain-language names for the model's inputs, shown as reasons on the website."""


def pct(x):
    return f"{x * 100:+.1f}%"


def share(x):
    return f"{x * 100:.1f}%"


def number(x):
    return f"{x:.1f}"


# feature -> (label, formatter)
FEATURES = {
    "return_1d": ("Price change on the day", pct),
    "close_to_ma10": ("Price vs its 10-day average", pct),
    "close_to_ma20": ("Price vs its 20-day average", pct),
    "close_to_ma50": ("Price vs its 50-day average", pct),
    "rsi_14": ("RSI, 14 days (0 to 100)", number),
    "macd_norm": ("MACD trend, as % of price", pct),
    "macd_signal_norm": ("MACD signal line, as % of price", pct),
    "macd_diff_norm": ("MACD vs its signal line, as % of price", pct),
    "volatility_21d": ("Volatility over 21 days, yearly rate", share),
    "momentum_5d": ("Price change over 5 days", pct),
    "momentum_10d": ("Price change over 10 days", pct),
    "momentum_20d": ("Price change over 20 days", pct),
    "obv_norm": ("Volume trend (OBV vs its average)", number),
    "atr_norm": ("Typical daily price range (ATR)", share),
    "nifty_return_1d": ("NIFTY 50 change on the day", pct),
    "india_vix": ("India VIX, the market fear index", number),
    "excess_return_vs_nifty": ("Change on the day vs NIFTY 50", pct),
    "sector_avg_return": ("Sector average change on the day", pct),
    "excess_return_vs_sector": ("Change on the day vs its sector", pct),
}
