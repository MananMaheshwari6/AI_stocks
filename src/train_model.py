"""
Train + evaluate the market model (XGBoost, 3-class: SELL / HOLD / BUY).

Split (chronological, with gaps >= the 5-day label horizon so that
overlapping labels can't leak across split boundaries):
    train : start        -> 2022-12-20
    val   : 2023-01-01   -> 2023-12-20   (used ONLY for early stopping)
    test  : 2024-01-01   -> end          (touched once, for final numbers)

Usage:
    pip install xgboost scikit-learn pandas --break-system-packages
    python train_model.py
"""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef,
                             classification_report, confusion_matrix)

LABELED_FILE = "../data/final/nifty50_features_labeled.csv"   # adjust path if needed
TRAIN_END = "2022-12-20"
VAL_START, VAL_END = "2023-01-01", "2023-12-20"
TEST_START = "2024-01-01"

CLASS_NAMES = ["SELL", "HOLD", "BUY"]
LABEL_MAP = {-1.0: 0, 0.0: 1, 1.0: 2}


def main():
    df = pd.read_csv(LABELED_FILE, parse_dates=["Date"])
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["label"]).copy()
    df["y"] = df["label"].map(LABEL_MAP).astype(int)

    # --- Make price-unit features scale-free (comparable across stocks) ---
    df["macd_norm"] = df["macd"] / df["Close"]
    df["macd_signal_norm"] = df["macd_signal"] / df["Close"]
    df["macd_diff_norm"] = df["macd_diff"] / df["Close"]
    df["atr_norm"] = df["atr_14"] / df["Close"]

    # Stock-agnostic features only: no ticker identity, no raw price levels.
    FEATURES = [
        "return_1d", "close_to_ma10", "close_to_ma20", "close_to_ma50",
        "rsi_14", "macd_norm", "macd_signal_norm", "macd_diff_norm",
        "volatility_21d", "momentum_5d", "momentum_10d", "momentum_20d",
        "obv_norm", "atr_norm", "nifty_return_1d", "india_vix",
        "excess_return_vs_nifty", "sector_avg_return", "excess_return_vs_sector",
    ]

    train = df[df["Date"] <= TRAIN_END]
    val = df[(df["Date"] >= VAL_START) & (df["Date"] <= VAL_END)]
    test = df[df["Date"] >= TEST_START]

    print(f"Rows  train={len(train)}  val={len(val)}  test={len(test)}")
    for name, part in [("train", train), ("val", val), ("test", test)]:
        dist = (part["y"].value_counts(normalize=True).sort_index() * 100).round(1)
        print(f"{name} label % -> " + ", ".join(f"{CLASS_NAMES[k]}={v}" for k, v in dist.items()))

    X_train, y_train = train[FEATURES], train["y"]
    X_val, y_val = val[FEATURES], val["y"]
    X_test, y_test = test[FEATURES], test["y"]

    # --- Model: modest regularization, no tuning (data is very noisy) ---
    model = XGBClassifier(
        objective="multi:softprob",
        n_estimators=500,
        learning_rate=0.05,
        max_depth=4,
        min_child_weight=20,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        early_stopping_rounds=30,
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    print(f"\nBest iteration (early stopping on val): {model.best_iteration}")

    proba = model.predict_proba(X_test)
    pred = proba.argmax(axis=1)

    # --- Baselines ---
    majority_class = int(y_train.mode()[0])
    pred_majority = np.full(len(y_test), majority_class)
    pred_momentum = np.where(test["momentum_5d"].fillna(0) > 0, 2, 0)  # BUY if rising else SELL

    def row(name, p):
        return {
            "model": name,
            "accuracy": round(accuracy_score(y_test, p), 4),
            "macro_F1": round(f1_score(y_test, p, average="macro"), 4),
            "MCC": round(matthews_corrcoef(y_test, p), 4),
        }

    results = pd.DataFrame([
        row("XGBoost", pred),
        row(f"Always {CLASS_NAMES[majority_class]} (majority)", pred_majority),
        row("Naive 5d momentum", pred_momentum),
    ])
    print("\n=== TEST SET RESULTS (2024 onward) ===")
    print(results.to_string(index=False))

    print("\nPer-class report (XGBoost):")
    print(classification_report(y_test, pred, target_names=CLASS_NAMES, digits=3))
    print("Confusion matrix (rows=actual, cols=predicted; SELL/HOLD/BUY):")
    print(confusion_matrix(y_test, pred))

    # --- Quick feature importance (gain) — talking point before SHAP ---
    imp = pd.Series(model.get_booster().get_score(importance_type="gain")).sort_values(ascending=False)
    print("\nTop 10 features by gain:")
    print(imp.head(10).round(2))

    # --- Save artifacts for later steps (SHAP, fusion, backtest) ---
    model.save_model("market_model_xgb.json")
    out = test[["Date", "ticker", "label"]].copy()
    out["pred"] = pred - 1  # back to -1/0/1
    out[["p_sell", "p_hold", "p_buy"]] = proba
    out.to_csv("market_model_test_predictions.csv", index=False)
    print("\nSaved: market_model_xgb.json, market_model_test_predictions.csv")


if __name__ == "__main__":
    main()