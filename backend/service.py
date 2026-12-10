"""
Keeps the latest prices and predictions in memory for the API.

Starts from the cache in data/live if there is one, then refreshes in the
background whenever a newer completed session should exist.
"""

import logging
import threading
import time
from datetime import datetime

import pandas as pd

from backend.descriptions import FEATURES
from market_model import config, fetch_live
from market_model.features import V1_FEATURES
from market_model.predict import FROZEN, P_COLS, load_model, predict_latest
from market_model.price_fixes import fix_prices
from paper_trading.accounts import Accounts
from paper_trading.sessions import scored_days, settled, to_sessions

log = logging.getLogger("uvicorn.error")
CHECK_EVERY = 60 * 60            # seconds between checks for a newer session
CONFIDENCE_BINS = [0, 0.36, 0.38, 0.40, 0.42, 0.45, 0.50, 1]


class Service:
    def __init__(self):
        self.model = load_model()
        self.past = pd.read_csv(FROZEN / "test_predictions.csv", parse_dates=["Date"])
        self.past["confidence"] = self.past[P_COLS].max(axis=1)
        self.past["correct"] = self.past["label"] == self.past["pred"]
        self.past["bin"] = pd.cut(self.past["confidence"], CONFIDENCE_BINS)
        self.market = self.table = self.prices = None
        self.accounts = Accounts(config.SIMULATOR_DB)
        self.sessions, self.nifty = {}, {}
        self.error: str | None = None
        self.refreshing = False

    # ---------- keeping the data fresh ----------
    def start(self):
        try:
            self._use(fetch_live.load_cached())
        except FileNotFoundError:
            log.info("No cached prices yet; downloading (about a minute)")
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            # Newest COMPLETE session, so a half-finished download is fetched again
            expected = str(fetch_live.last_expected_session(datetime.now(fetch_live.IST)).date())
            if not self.sessions or max(self.sessions) < expected:
                self.refresh()
            time.sleep(CHECK_EVERY if self.table is not None else 60)

    def refresh(self):
        self.refreshing = True
        try:
            market = fetch_live.fetch_market()
            # A partly failed download must not replace good data
            got = market["ohlcv"]["ticker"].nunique()
            if got < 45:
                raise RuntimeError(f"Yahoo returned only {got} stocks")
            self._use(market)
            fetch_live.save(market)
            self.error = None
        except Exception as e:  # network or Yahoo trouble: keep serving the old data
            log.exception("Refresh failed")
            self.error = str(e)
        finally:
            self.refreshing = False

    def _use(self, market: dict):
        table = predict_latest(market, self.model).set_index("ticker")
        prices = fix_prices(market["ohlcv"]).sort_values(["ticker", "Date"])
        days = scored_days(market, model=self.model)
        self.sessions = settled(to_sessions(days))
        self.nifty = {str(d.date()): float(c) for d, c in market["index"][["Date", "Close"]].itertuples(index=False)}
        self.market, self.prices, self.table = market, prices, table
        self.accounts.advance(self.sessions, self.nifty)     # live simulator accounts move on by themselves

    @property
    def as_of(self) -> pd.Timestamp:
        return self.table["Date"].max()

    # ---------- what the API returns ----------
    def status(self) -> dict:
        return {"ready": self.table is not None, "refreshing": self.refreshing, "error": self.error,
                "as_of": None if self.table is None else str(self.as_of.date())}

    def _company(self, ticker: str) -> dict:
        row = self.market["constituents"].set_index("yf_ticker").loc[ticker]
        return {"symbol": row["Symbol"], "name": row["Company Name"], "industry": row["Industry"]}

    def _summary(self, ticker: str) -> dict:
        r = self.table.loc[ticker]
        return {**self._company(ticker), "date": str(r["Date"].date()), "close": round(float(r["Close"]), 2),
                "change": round(float(r["return_1d"]), 4), "signal": r["signal"],
                "confidence": round(float(r["confidence"]), 4),
                "probabilities": {name: round(float(r[c]), 4) for name, c in zip(config.CLASS_NAMES, P_COLS)}}

    def _level(self, name: str) -> dict:
        close = self.market[name].sort_values("Date")["Close"]
        return {"value": round(float(close.iloc[-1]), 2),
                "change": round(float(close.iloc[-1] / close.iloc[-2] - 1), 4)}

    def overview(self) -> dict:
        return {**self.status(), "nifty": self._level("index"), "vix": self._level("vix"),
                "stocks": [self._summary(t) for t in self.table.index]}

    def stock(self, symbol: str) -> dict | None:
        ticker = symbol.upper().removesuffix(".NS") + ".NS"
        if ticker not in self.table.index:
            return None
        row = self.table.loc[ticker]
        reasons = [{"label": FEATURES[f][0],
                    "value": None if pd.isna(row[f]) else FEATURES[f][1](row[f]),
                    "push": round(float(row[f"shap_{f}"]), 4)} for f in V1_FEATURES]
        reasons.sort(key=lambda r: -abs(r["push"]))
        history = self.prices[self.prices["ticker"] == ticker].tail(250)
        return {**self._summary(ticker), "reasons": reasons[:8],
                "track_record": self._track_record(ticker, float(row["confidence"])),
                "history": [{"time": str(d.date()), "open": round(o, 2), "high": round(h, 2),
                             "low": round(lo, 2), "close": round(c, 2)}
                            for d, o, h, lo, c in history[["Date", "Open", "High", "Low", "Close"]]
                            .itertuples(index=False)]}

    def _track_record(self, ticker: str, confidence: float) -> dict:
        """How often past out-of-sample calls were right (2024 to September 2026)."""
        similar = self.past[self.past["bin"] == pd.cut([confidence], CONFIDENCE_BINS)[0]]
        own = self.past[self.past["ticker"] == ticker]
        return {"similar_confidence": {"accuracy": round(float(similar["correct"].mean()), 4), "calls": len(similar)},
                "this_stock": {"accuracy": round(float(own["correct"].mean()), 4), "calls": len(own),
                               "always_buy": round(float((own["label"] == 1).mean()), 4)} if len(own) else None}

    def model_report(self) -> dict:
        p = self.past
        real = p[p["label"] != 0]
        called = real[real["pred"] != 0]
        bins = p.groupby("bin", observed=True).agg(confidence=("confidence", "mean"),
                                                   accuracy=("correct", "mean"), calls=("correct", "size"))
        return {"period": [str(p["Date"].min().date()), str(p["Date"].max().date())], "calls": len(p),
                "accuracy": round(float(p["correct"].mean()), 4),
                "always_buy": round(float((p["label"] == 1).mean()), 4),
                "direction_accuracy": round(float((called["label"] == called["pred"]).mean()), 4),
                "direction_base_rate": round(float((real["label"] == 1).mean()), 4),
                "by_confidence": bins.round(4).to_dict("records")}
