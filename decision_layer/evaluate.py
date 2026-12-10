"""
Would the rule in combine.py have helped? Checked once, on January 2024 to March 2026.

Neither model was trained on that period and the rule has nothing tuned to it.
Writes reports/decision_layer/history.json.

Usage:
    python -m decision_layer.evaluate          (after news_model.evaluate_sentiment)
"""

import json

import numpy as np
import pandas as pd

from decision_layer.combine import decide, stock_scores
from market_model import config as market_config
from market_model.features import load_raw
from market_model.labeling import label_stock
from news_model import config, prices
from paper_trading.choose_rules import run
from paper_trading.engine import Rules
from paper_trading.sessions import scored_days, to_sessions

CODE = {"SELL": -1, "HOLD": 0, "BUY": 1}
OUT = market_config.REPORTS / "decision_layer"


def main():
    days = scored_days(load_raw()).copy()
    days["symbol"] = days["ticker"].str.removesuffix(".NS")
    labelled = pd.concat([label_stock(g) for _, g in days.sort_values("Date").groupby("ticker")], ignore_index=True)
    labelled = labelled[labelled["Date"] <= config.NEWS_END]

    news = prices.attach(pd.read_parquet(config.SCORED_FILE).rename(columns={"ours": "score"}))
    scores = stock_scores(news, ["session", "symbol"]).rename(columns={"session": "Date"})
    table = labelled.merge(scores, on=["Date", "symbol"], how="left")
    table["final"] = [decide(s, n) for s, n in zip(table["signal"], table["news_score"])]

    known = table.dropna(subset=["label"])
    right = {name: known[name].map(CODE) == known["label"] for name in ("signal", "final")}
    changed = known["signal"] != known["final"]
    by_day = pd.DataFrame({"gain": right["final"].astype(int) - right["signal"].astype(int), "day": known["Date"]})
    daily = by_day.groupby("day")["gain"].agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(0)
    draws = [(lambda d: d[:, 0].sum() / d[:, 1].sum())(daily[rng.integers(len(daily), size=len(daily))]) for _ in range(2000)]

    report = {"period": [str(known["Date"].min().date()), str(known["Date"].max().date())], "calls": len(known),
              "with_news": round(float(known["news_score"].notna().mean()), 4),
              "market_accuracy": round(float(right["signal"].mean()), 4),
              "final_accuracy": round(float(right["final"].mean()), 4),
              "difference_ci95": [round(float(v), 4) for v in np.percentile(draws, [2.5, 97.5])],
              "changed": {"calls": int(changed.sum()),
                          "market_right": round(float(right["signal"][changed].mean()), 4),
                          "final_right": round(float(right["final"][changed].mean()), 4)}}
    for side, opposite in (("BUY", 1), ("SELL", -1)):
        c = known[changed & (known["signal"] == side)]
        report["changed"][f"cancelled_{side}"] = {"calls": len(c), "would_have_been_right": round(float((c["label"] == opposite).mean()), 4),
                                                  "opposite_happened": round(float((c["label"] == -opposite).mean()), 4)}
    trading = {}
    for name in ("signal", "final"):
        r = run(to_sessions(table.drop(columns="signal").assign(signal=table[name])), Rules(), 100_000)
        trading["market" if name == "signal" else "market_and_news"] = {
            k: round(float(r[k]), 4) for k in ("return", "max_drawdown", "sharpe", "closed_trades", "hit_rate")}
    report["trading"] = trading
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "history.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
