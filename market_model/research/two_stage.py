"""
Market model v2: "will it move?" and "up or down?" are separate models.

P(move) comes from extra trees on all inputs; price swings are fairly
predictable. P(up | move) comes from a logistic regression that sees only how a
stock differs from the others that day and learns whether it beat the median
stock, so it cannot memorise "this was a bull market". Direction is mostly
noise, so that output is pulled halfway towards the training up-share.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from market_model.research.features_v2 import V2_FEATURES

SELL, HOLD, BUY = 0, 1, 2
SHRINK = 0.5
DIRECTION_FEATURES = [f for f in V2_FEATURES if f.startswith("rank_")] + [
    "excess_return_vs_nifty", "excess_return_vs_sector", "signed_volume_20d",
    "close_in_range", "gap", "vol_ratio_5_60", "beta_60d"]


def decide(proba: np.ndarray, usual: np.ndarray) -> np.ndarray:
    """
    Pick the class whose probability is highest RELATIVE to its usual level.

    Stocks drift upwards, so "highest probability wins" answers BUY over 80% of
    the time and almost never SELL. `usual` is the class mix in the training data.
    """
    return (proba / usual).argmax(1)


class TwoStage:
    """fit() needs a frame with V2_FEATURES, Date, y and forward_5d."""

    def __init__(self, direction: str = "logistic"):
        self.direction = direction

    def fit(self, train: pd.DataFrame) -> "TwoStage":
        self.move = make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesClassifier(400, min_samples_leaf=100, max_features=0.3, n_jobs=-1, random_state=42),
        ).fit(train[V2_FEATURES], train["y"] != HOLD)

        t = train.dropna(subset=["forward_5d"])
        beat = t["forward_5d"] > t.groupby("Date")["forward_5d"].transform("median")
        if self.direction == "logistic":
            self.up = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                    LogisticRegression(C=0.01, max_iter=500))
        else:
            self.up = XGBClassifier(n_estimators=200, learning_rate=0.02, max_depth=3, min_child_weight=300,
                                    subsample=0.7, colsample_bytree=0.5, reg_lambda=20, n_jobs=-1, random_state=42)
        self.up.fit(t[DIRECTION_FEATURES], beat)

        self.up_share = float((train.loc[train["y"] != HOLD, "y"] == BUY).mean())
        self.usual = train["y"].value_counts(normalize=True).sort_index().to_numpy()
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Columns: SELL, HOLD, BUY."""
        move = self.move.predict_proba(X[V2_FEATURES])[:, 1]
        up = self.up_share + SHRINK * (self.up.predict_proba(X[DIRECTION_FEATURES])[:, 1] - 0.5)
        return np.column_stack([move * (1 - up), 1 - move, move * up])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return decide(self.predict_proba(X), self.usual)
