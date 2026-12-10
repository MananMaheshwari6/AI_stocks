"""
Is our model better than FinBERT on Indian news? Two kinds of evidence:

1. Labels: SEntFiN test headlines, the NIFTY 50 part of them, and two sets of
   250 recent NIFTY 50 headlines labelled before any model was run on them.
2. Prices: does the score agree with what the stock did the same day, and does
   it predict what the stock did afterwards? Nobody's opinion is involved here.

Writes reports/news_v1/sentiment.json and data/news/headlines_scored.parquet.

Usage:
    .venv/Scripts/python -m news_model.evaluate_sentiment
"""

import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

from news_model import config, prices
from news_model.lists import is_plain_list
from news_model.sentiment import SentimentModel
from news_model.sentiment_data import load, load_recent

MODELS = {
    "ours": (str(config.MODEL_DIR), True),
    "finbert": ("ProsusAI/finbert", False),
    "finbert_india": ("Vansh180/FinBERT-India-v1", False),
}
DRAWS = 2000


def load_models() -> dict[str, SentimentModel]:
    return {name: SentimentModel(path, per_company) for name, (path, per_company) in MODELS.items()}


def resample(groups, draws: int = DRAWS, seed: int = 0):
    """Row numbers of bootstrap samples that keep each group (headline or day) together."""
    codes, unique = pd.factorize(pd.Series(groups).reset_index(drop=True))
    rows = pd.Series(np.arange(len(codes))).groupby(codes).apply(lambda s: s.to_numpy()).to_list()
    rng = np.random.default_rng(seed)
    for _ in range(draws):
        yield np.concatenate([rows[i] for i in rng.integers(len(unique), size=len(unique))])


def interval(values) -> list[float]:
    return [round(float(v), 4) for v in np.percentile(values, [2.5, 97.5])]


def label_scores(data: pd.DataFrame, probs: dict[str, np.ndarray]) -> dict:
    y = data["y"].to_numpy()
    pred = {name: p.argmax(1) for name, p in probs.items()}
    out = {"rows": len(y), "always the commonest label": round(float(np.bincount(y).max() / len(y)), 4)}
    for name, p in pred.items():
        out[name] = {"accuracy": round(accuracy_score(y, p), 4),
                     "macro_f1": round(f1_score(y, p, average="macro"), 4),
                     "mcc": round(float(matthews_corrcoef(y, p)), 4),
                     # good news called bad or bad news called good: the mistake that matters most
                     "opposite": round(float((np.abs(p - y) == 2).mean()), 4)}
    for other in [n for n in pred if n != "ours"]:
        diffs = [f1_score(y[r], pred["ours"][r], average="macro") - f1_score(y[r], pred[other][r], average="macro")
                 for r in resample(data["headline"], 1000)]
        out[f"ours minus {other}, macro_f1"] = {
            "difference": round(out["ours"]["macro_f1"] - out[other]["macro_f1"], 4), "ci95": interval(diffs)}
    return out


def rank_correlation(a, b) -> float:
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def price_scores(table: pd.DataFrame, target: str, names: list[str]) -> dict:
    """Rank correlation between the score and the stock's return relative to the other stocks."""
    d = table.dropna(subset=[target]).reset_index(drop=True)
    y = d[target].to_numpy()
    samples = list(resample(d["session"], 1000))
    drawn = {n: np.array([rank_correlation(d[n].to_numpy()[r], y[r]) for r in samples]) for n in names}
    out = {"stock_days": len(d)}
    for n in names:
        s = d[n].to_numpy()
        clear = np.abs(s) > 0.5
        out[n] = {"correlation": round(rank_correlation(s, y), 4), "ci95": interval(drawn[n]),
                  "clear_calls": int(clear.sum()),
                  "direction_right": round(float((np.sign(s[clear]) == np.sign(y[clear])).mean()), 4),
                  "avg_move_in_called_direction_pct": round(float((np.sign(s[clear]) * y[clear]).mean() * 100), 3)}
    for other in [n for n in names if n != "ours"]:
        out[f"ours minus {other}"] = {"difference": round(out["ours"]["correlation"] - out[other]["correlation"], 4),
                                      "ci95": interval(drawn["ours"] - drawn[other])}
    return out


def main():
    models = load_models()
    test = load().query("split == 'test'")
    sets = {"sentfin_test": test, "sentfin_test_nifty50": test[test["nifty50"]],
            "sentfin_test_mixed": test[test["mixed"]], "recent_nifty50_set1": load_recent(1), "recent_nifty50_set2": load_recent(2)}
    # The model was taught that plain lists are neutral, and the labeller had the same view, so also score without them
    recent = sets["recent_nifty50_set2"]
    sets["recent_nifty50_set2_without_lists"] = recent[~recent["headline"].map(is_plain_list)]
    report = {"labels": {}, "prices": {}}
    for name, data in sets.items():
        probs = {m: model.predict_proba(data["headline"], data["entity"]) for m, model in models.items()}
        report["labels"][name] = label_scores(data, probs)
        print(name, json.dumps(report["labels"][name], indent=1), flush=True)

    news = pd.read_parquet(config.HEADLINES_FILE)
    for m, model in models.items():
        p = model.predict_proba(news["headline"], news["name"])
        news[[f"{m}_{label}" for label in config.LABELS]] = p
        news[m] = p[:, 2] - p[:, 0]
    news.to_parquet(config.SCORED_FILE, index=False)

    joined = prices.attach(news)
    joined = joined[joined["date"] >= config.TEST_START]
    names = list(models)
    for group, rows in {"all headlines": joined, "without price-move headlines": joined[~joined["describes_move"]]}.items():
        table = prices.per_stock_session(rows, names)
        report["prices"][group] = {t: price_scores(table, t, names) for t in ["same_day", *prices.AFTER]}
        print(group, json.dumps(report["prices"][group], indent=1), flush=True)
    config.OUT.mkdir(parents=True, exist_ok=True)
    (config.OUT / "sentiment.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
