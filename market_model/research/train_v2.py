"""
Evaluate model v2 (the recipe chosen in experiments.py) on the test period.

2024, 2025 and 2026 are each predicted by a model trained only on the years before.

Usage:
    python -m market_model.research.train_v2
"""

import pandas as pd

from market_model import config
from market_model.research.experiments import GAP, dataset, score
from market_model.research.two_stage import TwoStage

OUT = config.MODELS / "work_v2"
METRICS = ["logloss", "accuracy", "macro_f1", "mcc", "dir_acc", "up_share", "dir_auc", "rank_ic", "ic_t"]
P_COLS = ["p_sell", "p_hold", "p_buy"]


def walk_forward(df: pd.DataFrame, years=(2024, 2025, 2026)) -> pd.DataFrame:
    """Out-of-sample predictions, including the newest rows that have no label yet."""
    parts = []
    for year in years:
        train = df[(df["Date"] <= pd.Timestamp(year=year, month=1, day=1) - GAP) & df["y"].notna()]
        part = df[df["Date"].dt.year == year].copy()
        model = TwoStage().fit(train)
        part[P_COLS] = model.predict_proba(part)
        part["pred"] = model.predict(part) - 1
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def score_rows(p: pd.DataFrame) -> dict:
    p = p[p["y"].notna()]
    return {k: round(float(v), 4) for k, v in
            score(p, p[P_COLS].to_numpy(), p["pred"].to_numpy() + 1).items() if k in METRICS}


def compare_with_v1(v2: pd.DataFrame) -> pd.DataFrame:
    """Both models on exactly the same rows."""
    v1 = pd.read_csv(config.MODELS / "market_v1" / "test_predictions.csv", parse_dates=["Date"])
    base = v2[["Date", "ticker", "y", "forward_5d"]]
    v1 = base.merge(v1, on=["Date", "ticker"])
    same = v2.merge(v1[["Date", "ticker"]], on=["Date", "ticker"])
    return pd.DataFrame({"v1": score_rows(v1), "v2": score_rows(same)}).T


def main():
    df = dataset()
    predictions = walk_forward(df)
    table = compare_with_v1(predictions)
    pd.set_option("display.width", 200)
    print("=== TEST 2024 onward, same rows ===")
    print(table.to_string())
    print("v2 share of SELL/HOLD/BUY:", predictions["pred"].value_counts(normalize=True).sort_index().round(3).tolist())

    OUT.mkdir(parents=True, exist_ok=True)
    predictions[["Date", "ticker", "label", "pred", *P_COLS]].to_csv(OUT / "test_predictions.csv", index=False)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
