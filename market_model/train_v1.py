"""
Train + evaluate the market model (XGBoost, 3-class: SELL / HOLD / BUY).

Split (chronological, with gaps >= the 5-day label horizon so that
overlapping labels can't leak across split boundaries):
    train : start        -> 2022-12-20
    val   : 2023-01-01   -> 2023-12-20   (used ONLY for early stopping)
    test  : 2024-01-01   -> end          (touched once, for final numbers)

Usage:
    python -m market_model.train_v1
"""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef,
                             classification_report, confusion_matrix)

from market_model import config
from market_model.config import (CLASS_NAMES, LABEL_MAP, LABELED_FILE, TEST_START,
                                 TRAIN_END, VAL_END, VAL_START)
from market_model.features import V1_FEATURES as FEATURES
from market_model.features import add_scale_free

OUT = config.MODELS / "work_v1"   # scratch output; `freeze` turns it into a release


def main():
    df = pd.read_csv(LABELED_FILE, parse_dates=["Date"])
    df = df.dropna(subset=["label"]).copy()
    df["y"] = df["label"].map(LABEL_MAP).astype(int)

    df = add_scale_free(df)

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
    OUT.mkdir(parents=True, exist_ok=True)
    model.save_model(OUT / "model.json")
    out = test[["Date", "ticker", "label"]].copy()
    out["pred"] = pred - 1  # back to -1/0/1
    out[["p_sell", "p_hold", "p_buy"]] = proba
    out.to_csv(OUT / "test_predictions.csv", index=False)
    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()
