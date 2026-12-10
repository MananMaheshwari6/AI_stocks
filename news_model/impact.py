"""
Can headlines predict the price AFTER they are published?

Two questions, each answered on 2024-2026 after learning from 2020-2022 and
choosing settings on 2023:

- direction: does the stock beat the average NIFTY 50 stock over the next 5 days?
- size: does the stock make an unusually big move the next day, up or down?

Each is tried with no news (what the price alone knows), with FinBERT's reading
of the news, and with ours. News is only useful if it beats "no news".

Writes reports/news_v1/impact.json.

Usage:
    .venv/Scripts/python -m news_model.impact
"""

import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from news_model import config, prices
from news_model.evaluate_sentiment import interval, load_models, resample

TOPICS = 32
STRENGTHS = [0.0001, 0.001, 0.01, 0.1, 1.0]


def build_table(news: pd.DataFrame, vectors: dict[str, np.ndarray]) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """One row per stock and session, plus the feature names each version may use."""
    train = (news["date"] <= config.TRAIN_END).to_numpy()
    columns = {}
    for name, v in vectors.items():
        topics = PCA(TOPICS, random_state=0).fit(v[train]).transform(v)     # learned from training headlines only
        columns[name] = [f"{name}_{label}" for label in config.LABELS] + [f"{name}_topic{i}" for i in range(TOPICS)]
        news = pd.concat([news, pd.DataFrame(topics, columns=columns[name][3:], index=news.index)], axis=1)
    news["move_share"] = news["describes_move"].astype(float)
    table = prices.per_stock_session(prices.attach(news), sum(columns.values(), []) + ["move_share"])

    history = prices.stock_returns().rename(columns={"Date": "session", "same_day": "move_today"})
    table = table.merge(history[["session", "symbol", "move_today"]], on=["session", "symbol"])
    table["log_volatility"] = np.log(table["volatility_21d"])
    table["move_today_size"] = (table["move_today"] / table["volatility_21d"]).abs()
    table["log_headlines"] = np.log(table["headlines"])
    price = ["log_volatility", "move_today", "move_today_size"]
    features = {"no news": price, "headline count": price + ["log_headlines", "move_share"]}
    features |= {name: price + ["log_headlines", "move_share"] + c for name, c in columns.items()}
    return table.dropna(subset=price + list(prices.AFTER)), features


def evaluate(table: pd.DataFrame, features: dict, y: pd.Series) -> dict:
    # Stop training 5 sessions before validation starts so its outcomes are known by then
    train = table["session"] <= config.TRAIN_END
    val = table["session"].between(config.VAL_START, config.VAL_END)
    test = table["session"] >= config.TEST_START
    probs, out = {}, {"rows": {"train": int(train.sum()), "val": int(val.sum()), "test": int(test.sum())},
                      "share of yes in test": round(float(y[test].mean()), 4)}
    for name, cols in features.items():
        fitted = [make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000)).fit(table.loc[train, cols], y[train])
                  for c in STRENGTHS]
        val_auc = [roc_auc_score(y[val], m.predict_proba(table.loc[val, cols])[:, 1]) for m in fitted]
        best = int(np.argmax(val_auc))
        probs[name] = fitted[best].predict_proba(table.loc[test, cols])[:, 1]
        out[name] = {"validation_auc": round(val_auc[best], 4),
                     "test_auc": round(roc_auc_score(y[test], probs[name]), 4)}
    truth = y[test].to_numpy()
    samples = list(resample(table.loc[test, "session"], 1000))
    drawn = {n: np.array([roc_auc_score(truth[r], p[r]) for r in samples]) for n, p in probs.items()}
    for name in probs:
        out[name]["ci95"] = interval(drawn[name])
    for a, b in [("finbert", "no news"), ("ours", "no news"), ("ours", "headline count"), ("ours", "finbert")]:
        out[f"{a} minus {b}"] = {"difference": round(out[a]["test_auc"] - out[b]["test_auc"], 4),
                                 "ci95": interval(drawn[a] - drawn[b])}
    return out


def main():
    news = pd.read_parquet(config.SCORED_FILE)
    models = load_models()
    vectors = {n: models[n].embed(news["headline"], news["name"]) for n in ("finbert", "ours")}
    table, features = build_table(news, vectors)
    big = table["next_day"].abs() > table["volatility_21d"] / np.sqrt(252)      # stored per year, needed per day
    report = {"direction, next 5 days": evaluate(table, features, (table["next_5_days"] > 0).astype(int)),
              "big move, next day": evaluate(table, features, big.astype(int))}
    (config.OUT / "impact.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
