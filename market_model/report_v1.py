"""
Demo artifacts for the market model:
  1) Direction skill among HIGH-confidence calls (is confidence informative for direction?)
  2) Sample prediction table for one stock (what you'd show live)
  3) SHAP plots (global importance + per-class beeswarms), saved as PNGs

Usage:
    python -m market_model.report_v1
"""

import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save to files; no display needed
import matplotlib.pyplot as plt
import shap
from xgboost import XGBClassifier

from market_model.config import CLASS_NAMES, LABELED_FILE, MODELS, REPORTS, TEST_START
from market_model.features import V1_FEATURES as FEATURES
from market_model.features import add_scale_free

PRED_FILE = MODELS / "market_v1" / "test_predictions.csv"
MODEL_FILE = MODELS / "market_v1" / "model.json"
OUT = REPORTS / "market_v1"
DEMO_TICKER = "RELIANCE.NS"


# ---------- 0) Direction skill and confidence, all test rows ----------
def overall_check(p: pd.DataFrame):
    real = p[p["label"] != 0]
    called = real[real["pred"] != 0]
    print(f"Directional accuracy: {(called['label'] == called['pred']).mean():.4f} (n={len(called)})")
    print(f"Base rate (BUY share of real moves): {(real['label'] == 1).mean():.4f}")
    conf = p[["p_sell", "p_hold", "p_buy"]].max(axis=1)
    correct = (p["label"] == p["pred"]).groupby(pd.qcut(conf, 5), observed=True)
    print("Accuracy by confidence quintile:")
    print(correct.agg(["mean", "count"]).round(3), "\n")


# ---------- 1) High-confidence direction check ----------
def high_confidence_check(p: pd.DataFrame):
    p = p.copy()
    p["conf"] = p[["p_sell", "p_hold", "p_buy"]].max(axis=1)
    cutoff = p["conf"].quantile(0.80)
    top = p[(p["conf"] >= cutoff) & (p["label"] != 0) & (p["pred"] != 0)]
    acc = (top["label"] == top["pred"]).mean()
    base = (p[(p["conf"] >= cutoff) & (p["label"] != 0)]["label"] == 1).mean()
    print("=== High-confidence (top 20%) directional check ===")
    print(f"Directional accuracy: {acc:.4f}  (n={len(top)})")
    print(f"Base rate (BUY share of real moves in same rows): {base:.4f}")
    print("If these two are close, confidence is informing the volatility call, not direction.\n")


# ---------- 2) Sample prediction table ----------
def sample_table(p: pd.DataFrame, ticker: str, n: int = 10):
    names = {-1: "SELL", 0: "HOLD", 1: "BUY"}
    t = p[p["ticker"] == ticker].sort_values("Date").tail(n).copy()
    if t.empty:
        print(f"No rows for {ticker} in predictions file.\n")
        return
    t["prediction"] = t["pred"].map(names)
    t["actual"] = t["label"].map(names)
    t["confidence"] = t[["p_sell", "p_hold", "p_buy"]].max(axis=1).round(3)
    cols = ["Date", "prediction", "confidence", "p_sell", "p_hold", "p_buy", "actual"]
    print(f"=== Last {n} labeled test-period predictions: {ticker} ===")
    print(t[cols].round(3).to_string(index=False))
    print("(Last rows may be missing: the final 5 days of any stock have no label yet.)\n")


# ---------- 3) SHAP ----------
def shap_plots():
    df = pd.read_csv(LABELED_FILE, parse_dates=["Date"])
    df = df.dropna(subset=["label"])
    df = add_scale_free(df)

    test = df[df["Date"] >= TEST_START]
    X = test[FEATURES].sample(n=min(3000, len(test)), random_state=42)

    model = XGBClassifier()
    model.load_model(MODEL_FILE)
    explainer = shap.TreeExplainer(model.get_booster())
    sv = explainer.shap_values(X)

    # shap versions differ: list of (n, f) arrays vs one (n, f, classes) array
    if isinstance(sv, list):
        per_class = sv
    else:
        per_class = [sv[:, :, k] for k in range(sv.shape[2])]

    # Global importance (mean |SHAP| across classes)
    plt.figure()
    shap.summary_plot(per_class, X, plot_type="bar", class_names=CLASS_NAMES, show=False)
    plt.tight_layout()
    plt.savefig(OUT / "shap_global_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Per-class beeswarm: direction of each feature's effect
    for k, name in enumerate(CLASS_NAMES):
        plt.figure()
        shap.summary_plot(per_class[k], X, show=False)
        plt.title(f"SHAP: effect of each feature on P({name})")
        plt.tight_layout()
        plt.savefig(OUT / f"shap_{name.lower()}.png", dpi=150, bbox_inches="tight")
        plt.close()

    print("Saved: shap_global_bar.png, shap_sell.png, shap_hold.png, shap_buy.png")


def main():
    p = pd.read_csv(PRED_FILE, parse_dates=["Date"])
    overall_check(p)
    high_confidence_check(p)
    sample_table(p, DEMO_TICKER)
    shap_plots()


if __name__ == "__main__":
    main()
