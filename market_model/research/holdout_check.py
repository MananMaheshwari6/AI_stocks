"""
Compare v1 and v2 with day-level confidence intervals, on
  (a) the 2024+ test period, and
  (b) sessions after 2026-09-23, downloaded after both recipes were fixed.

Days, not rows, are resampled (in blocks of 5) because 50 stocks on one day
move together and labels overlap for 5 days.

Usage:
    python -m market_model.research.holdout_check
"""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from market_model import config
from market_model.research.experiments import GAP, dataset
from market_model.features import V1_FEATURES
from market_model.fetch_live import fetch_market
from market_model.research.train_v2 import P_COLS, score_rows
from market_model.research.two_stage import TwoStage

NEW_DATA_START = "2026-09-24"
KEYS = ["Date", "ticker"]


def row_scores(p: pd.DataFrame) -> pd.DataFrame:
    proba, y = p[P_COLS].to_numpy(), p["y"].astype(int).to_numpy()
    return pd.DataFrame({"Date": p["Date"].to_numpy(),
                         "logloss": -np.log(proba[np.arange(len(p)), y]),
                         "accuracy": (p["pred"].to_numpy() + 1 == y).astype(float)})


def difference_ci(v1: pd.DataFrame, v2: pd.DataFrame, reps=2000, block=5) -> pd.DataFrame:
    """v2 minus v1 with a 95% block-bootstrap interval."""
    a, b = row_scores(v1), row_scores(v2)
    diff = (b[["logloss", "accuracy"]] - a[["logloss", "accuracy"]]).assign(Date=a["Date"])
    by_day = diff.groupby("Date")
    sums, counts = by_day.sum().to_numpy(), by_day.size().to_numpy()
    rng, n = np.random.default_rng(0), len(counts)
    starts = rng.integers(0, max(n - block + 1, 1), size=(reps, int(np.ceil(n / block))))
    idx = (starts[:, :, None] + np.arange(block)).reshape(reps, -1).clip(max=n - 1)
    boot = sums[idx].sum(1) / counts[idx].sum(1)[:, None]
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    return pd.DataFrame({"v2 - v1": sums.sum(0) / counts.sum(), "low": low, "high": high},
                        index=["logloss", "accuracy"]).round(4)


def report(name: str, v1: pd.DataFrame, v2: pd.DataFrame):
    always_buy = v2.assign(pred=1)
    table = pd.DataFrame({"v1": score_rows(v1), "v2": score_rows(v2), "always BUY": score_rows(always_buy)}).T
    table.loc["always BUY", ["logloss", "dir_auc", "rank_ic", "ic_t"]] = np.nan
    print(f"\n=== {name}: {v2['Date'].nunique()} days, {len(v2)} rows ===")
    print(table.to_string())
    print(difference_ci(v1, v2).to_string())


def main():
    pd.set_option("display.width", 200)
    v1 = pd.read_csv(config.MODELS / "market_v1" / "test_predictions.csv", parse_dates=["Date"])
    v2 = pd.read_csv(config.MODELS / "work_v2" / "test_predictions.csv", parse_dates=["Date"])
    old = dataset()
    v2 = v2.merge(v1[KEYS], on=KEYS).merge(old[KEYS + ["y", "forward_5d"]], on=KEYS).sort_values(KEYS)
    v1 = v1.merge(old[KEYS + ["y", "forward_5d"]], on=KEYS).sort_values(KEYS)
    report("Test 2024 to Sep 2026", v1, v2)

    # v1's obv_norm depends on where history starts, so it needs the full 10 years
    new = dataset(fetch_market())
    new = new[(new["Date"] >= NEW_DATA_START) & new["y"].notna()].sort_values(KEYS)
    cut = pd.Timestamp("2026-01-01") - GAP           # same model as the 2026 test fold
    model2 = TwoStage().fit(old[(old["Date"] <= cut) & old["y"].notna()])
    model1 = XGBClassifier()
    model1.load_model(config.MODELS / "market_v1" / "model.json")

    p1, p2 = new.copy(), new.copy()
    p1[P_COLS] = model1.predict_proba(new[V1_FEATURES])
    p1["pred"] = p1[P_COLS].to_numpy().argmax(1) - 1
    p2[P_COLS] = model2.predict_proba(new)
    p2["pred"] = model2.predict(new) - 1
    report("Never-seen data since 24 Sep 2026", p1, p2)


if __name__ == "__main__":
    main()
