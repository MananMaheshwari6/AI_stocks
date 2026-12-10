"""
Live prediction: the frozen v1 model applied to the latest completed session.

Usage:
    python -m market_model.predict RELIANCE      # one stock
    python -m market_model.predict               # every NIFTY 50 stock
"""

import sys

import numpy as np
import pandas as pd
import xgboost
from xgboost import XGBClassifier

from market_model import config
from market_model.features import V1_FEATURES, add_scale_free, build_features

FROZEN = config.MODELS / "market_v1"
P_COLS = ["p_sell", "p_hold", "p_buy"]


def load_model() -> XGBClassifier:
    model = XGBClassifier()
    model.load_model(FROZEN / "model.json")
    return model


def latest_features(market: dict) -> pd.DataFrame:
    """The newest feature row of every current NIFTY 50 stock."""
    df = add_scale_free(build_features(**market)).sort_values("Date")
    latest = df.groupby("ticker").tail(1)
    current = set(market["constituents"]["yf_ticker"])
    return latest[latest["ticker"].isin(current)].sort_values("ticker").reset_index(drop=True)


def explain(model: XGBClassifier, X: pd.DataFrame) -> np.ndarray:
    """
    SHAP contributions, shape (rows, classes, features), in log-odds.

    Centred across classes: a positive value pushes towards that class and away
    from the other two. (Adding a constant to all classes changes nothing.)
    """
    booster = model.get_booster()
    shap = booster.predict(xgboost.DMatrix(X), pred_contribs=True,
                           iteration_range=(0, model.best_iteration + 1))[:, :, :-1]
    return shap - shap.mean(axis=1, keepdims=True)


def predict_latest(market: dict, model: XGBClassifier | None = None) -> pd.DataFrame:
    """One row per stock: signal, probabilities, and a SHAP column per feature."""
    model = model or load_model()
    rows = latest_features(market)
    proba = model.predict_proba(rows[V1_FEATURES])
    best = proba.argmax(1)
    rows[P_COLS] = proba
    rows["signal"] = [config.CLASS_NAMES[k] for k in best]
    rows["confidence"] = proba.max(1)
    reasons = explain(model, rows[V1_FEATURES])[np.arange(len(rows)), best]
    return rows.join(pd.DataFrame(reasons, columns=[f"shap_{f}" for f in V1_FEATURES]))


def main():
    from market_model.fetch_live import fetch_market, save
    market = fetch_market()
    save(market)
    table = predict_latest(market)
    if len(sys.argv) > 1:
        table = table[table["ticker"] == sys.argv[1].upper().removesuffix(".NS") + ".NS"]
        if table.empty:
            sys.exit(f"{sys.argv[1]} is not in the NIFTY 50 list")
    print(table[["ticker", "Date", "Close", "signal", "confidence", *P_COLS]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
