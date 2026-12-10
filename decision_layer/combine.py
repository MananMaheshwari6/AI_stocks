"""
The final BUY, HOLD or SELL: the market model decides, and news can only cancel.

- BUY with clearly bad news becomes HOLD
- SELL with clearly good news becomes HOLD
- everything else stays as the market model said

News never creates a BUY or SELL, because tests on 2024-2026 found no link
between news and later returns (reports/news_v1, reports/decision_layer).
"""

import pandas as pd

from news_model.lists import is_plain_list

CLEAR = 0.5       # news score from -1 (bad) to +1 (good); the same cut-off the news model was tested with


def news_view(score: float | None) -> str:
    """"bad", "good", "unclear", or "none" when there is no news."""
    if score is None or pd.isna(score):
        return "none"
    return "bad" if score <= -CLEAR else "good" if score >= CLEAR else "unclear"


def decide(market_signal: str, score: float | None) -> str:
    view = news_view(score)
    cancelled = (market_signal == "BUY" and view == "bad") or (market_signal == "SELL" and view == "good")
    return "HOLD" if cancelled else market_signal


def stock_scores(news: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """
    Average headline score and number of headlines per group.

    `news` has headline and score. Lists such as "Stocks to watch: ..." say
    nothing about a company, so they must not dilute real news.
    """
    real = news[~news["headline"].map(is_plain_list).astype(bool)]
    return real.groupby(by)["score"].agg(news_score="mean", headlines="size").reset_index()
