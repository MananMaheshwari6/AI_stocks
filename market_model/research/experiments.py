"""
Walk-forward comparison of candidate market models, on data up to 2023 ONLY.

For each year 2019..2023: train on everything before it, predict that year.
Trees use the last training year for early stopping, then are refitted on all
the training data with that number of trees. The 2024+ test period is cut off
before anything is computed, so it cannot influence which model is chosen.

Usage:
    python -m market_model.research.experiments
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, matthews_corrcoef, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer
from xgboost import XGBClassifier

from market_model import config
from market_model.features import V1_FEATURES, add_scale_free, build_features, load_raw
from market_model.labeling import label_stock
from market_model.research.features_v2 import V2_FEATURES, add_v2_features
from market_model.research.two_stage import TwoStage, decide

FOLD_YEARS = [2019, 2020, 2021, 2022, 2023]
GAP = pd.Timedelta(days=12)     # longer than 5 trading days: labels cannot overlap a split


def dataset(raw: dict | None = None) -> pd.DataFrame:
    """Features + label + next-5-day return (the last is for scoring only)."""
    raw = raw or load_raw()
    df = add_scale_free(build_features(**raw))
    df = add_v2_features(df, raw["index"], raw["vix"])
    df = pd.concat([label_stock(g) for _, g in df.groupby("ticker")], ignore_index=True)
    df["forward_5d"] = df.groupby("ticker")["Close"].shift(-config.MAX_HORIZON) / df["Close"] - 1
    df["y"] = df["label"].map(config.LABEL_MAP)
    return df


def xgb(trees=600, early=None, seed=42, **overrides):
    params = dict(objective="multi:softprob", learning_rate=0.05, max_depth=4, min_child_weight=20,
                  subsample=0.8, colsample_bytree=0.8, eval_metric="mlogloss", n_jobs=-1)
    return XGBClassifier(n_estimators=trees, early_stopping_rounds=early, random_state=seed,
                         **{**params, **overrides})


def fit_xgb(train: pd.DataFrame, features: list[str], refit=True, seeds=(42,), **overrides):
    """Early-stop on the last year of `train`; optionally refit on all of it."""
    cut = train["Date"].max() - pd.DateOffset(years=1)
    fit, val = train[train["Date"] <= cut - GAP], train[train["Date"] > cut]
    first = xgb(early=30, **overrides)
    first.fit(fit[features], fit["y"], eval_set=[(val[features], val["y"])], verbose=False)
    if not refit:
        return [first]
    trees = max(first.best_iteration + 1, 20)
    return [xgb(trees, seed=s, **overrides).fit(train[features], train["y"]) for s in seeds]


def fit_logistic(train, features):
    model = make_pipeline(SimpleImputer(strategy="median"),
                          QuantileTransformer(output_distribution="normal", random_state=0),
                          LogisticRegression(C=0.01, max_iter=500))
    return [model.fit(train[features], train["y"])]


def fit_extra_trees(train, features):
    model = make_pipeline(SimpleImputer(strategy="median"),
                          ExtraTreesClassifier(400, min_samples_leaf=100, max_features=0.3,
                                               n_jobs=-1, random_state=42))
    return [model.fit(train[features], train["y"])]


SLOW = dict(learning_rate=0.02, max_depth=3, min_child_weight=200, colsample_bytree=0.4, reg_lambda=20)
CANDIDATES = {
    "v1 (baseline)": lambda t: (V1_FEATURES, fit_xgb(t, V1_FEATURES, refit=False)),
    "v1 + refit on latest year": lambda t: (V1_FEATURES, fit_xgb(t, V1_FEATURES)),
    "v2 features": lambda t: (V2_FEATURES, fit_xgb(t, V2_FEATURES)),
    "v2 features, regularised": lambda t: (V2_FEATURES, fit_xgb(t, V2_FEATURES, seeds=(1, 2, 3), **SLOW)),
    "v2 features, logistic": lambda t: (V2_FEATURES, fit_logistic(t, V2_FEATURES)),
    "v2 features, extra trees": lambda t: (V2_FEATURES, fit_extra_trees(t, V2_FEATURES)),
    "v1 features, extra trees": lambda t: (V1_FEATURES, fit_extra_trees(t, V1_FEATURES)),
    "two-stage, logistic direction": lambda t: (V2_FEATURES, [TwoStage("logistic").fit(t)]),
    "two-stage, tree direction": lambda t: (V2_FEATURES, [TwoStage("trees").fit(t)]),
}


def average_proba(models, X) -> np.ndarray:
    return np.mean([m.predict_proba(X) for m in models], axis=0)


def daily_ic(df: pd.DataFrame, score) -> pd.Series:
    """Per-day rank correlation between the score and the next 5-day return."""
    d = df.assign(score=score).dropna(subset=["forward_5d"])
    return d.groupby("Date").apply(
        lambda g: spearmanr(g["score"], g["forward_5d"])[0] if len(g) > 10 else np.nan,
        include_groups=False).dropna()


def score(df: pd.DataFrame, proba: np.ndarray, pred: np.ndarray | None = None) -> dict:
    """`pred` defaults to the most likely class; pass decide(...) to score another rule."""
    y = df["y"].astype(int)
    pred = proba.argmax(1) if pred is None else pred
    moved = (y != 1).to_numpy()
    tilt = proba[:, 2] - proba[:, 0]
    called = moved & (pred != 1)
    ic = daily_ic(df, tilt)
    return {
        "logloss": log_loss(y, proba, labels=[0, 1, 2]),
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "mcc": matthews_corrcoef(y, pred),
        "dir_acc": (pred[called] == y[called]).mean() if called.any() else np.nan,
        "up_share": (y[moved] == 2).mean(),
        "dir_auc": roc_auc_score(y[moved] == 2, tilt[moved]),   # 0.5 = no direction skill
        "rank_ic": ic.mean(),                                    # 0 = no stock-picking skill
        "ic_t": ic.mean() / ic.std() * np.sqrt(len(ic) / config.MAX_HORIZON),
    }


def main():
    df = dataset()
    df = df[(df["Date"] < config.TEST_START) & df["y"].notna()]
    df = df[df["Date"] <= config.VAL_END]
    rows, stored = [], {}
    for year in FOLD_YEARS:
        start = pd.Timestamp(year=year, month=1, day=1)
        train, test = df[df["Date"] <= start - GAP], df[df["Date"].dt.year == year]
        for name, fit in CANDIDATES.items():
            features, models = fit(train)
            stored[name, year] = average_proba(models, test[features])
        trees = np.mean([stored["v2 features, regularised", year], stored["v2 features, extra trees", year]], axis=0)
        stored["blend: regularised + extra trees", year] = trees
        stored["blend: v1 + extra trees", year] = np.mean(
            [stored["v1 (baseline)", year], stored["v1 features, extra trees", year]], axis=0)
        stored["blend: regularised + extra trees + logistic", year] = (2 * trees + stored["v2 features, logistic", year]) / 3
        rows += [{"model": n, "year": year, **score(test, p)} for (n, yr), p in stored.items() if yr == year]
        usual = train["y"].value_counts(normalize=True).sort_index().to_numpy()
        for name in ("v1 (baseline)", "two-stage, logistic direction"):
            p = stored[name, year]
            rows.append({"model": f"{name}, vs-usual rule", "year": year, **score(test, p, decide(p, usual))})
        print(f"{year} done", flush=True)

    results = pd.DataFrame(rows)
    out = config.REPORTS / "market_v2"
    out.mkdir(parents=True, exist_ok=True)
    results.round(5).to_csv(out / "walk_forward_2019_2023.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nAverage over 2019-2023:")
    print(results.drop(columns="year").groupby("model", sort=False).mean().round(4).to_string())
    for metric in ("logloss", "dir_auc", "rank_ic"):
        print(f"\n{metric} by year:")
        print(results.pivot(index="model", columns="year", values=metric).round(4).to_string())


if __name__ == "__main__":
    main()
