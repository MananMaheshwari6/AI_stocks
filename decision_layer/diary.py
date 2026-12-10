"""
The prediction diary: every day's final calls, written down before the market opens.

The calls made after session D can still change while news comes in. They are
locked at the next open (9:15 IST on the next weekday), and never change after
that. A day that was first written after its lock (the laptop was off) is marked
late. It still uses only news first seen before the lock, so it is honest, but
it is not proof of having predicted anything in advance.
"""

import sqlite3
from contextlib import contextmanager
from datetime import datetime, time, timedelta
from pathlib import Path

import pandas as pd

from decision_layer.combine import decide, stock_scores
from market_model.config import ROOT
from market_model.fetch_live import IST
from market_model.labeling import label_stock
from market_model.predict import P_COLS

DB_FILE = ROOT / "data" / "simulator" / "diary.db"
FIRST_DAY = "2026-12-10"         # news collection started; earlier days have no live news
MARKET_OPEN = time(9, 15)
COLUMNS = ["date", "ticker", "market", "p_sell", "p_hold", "p_buy", "news_score", "headlines", "final", "saved_at", "late"]
CODE = {"SELL": -1, "HOLD": 0, "BUY": 1}
SCHEMA = """CREATE TABLE IF NOT EXISTS calls (
    date TEXT NOT NULL, ticker TEXT NOT NULL, market TEXT NOT NULL, p_sell REAL NOT NULL, p_hold REAL NOT NULL,
    p_buy REAL NOT NULL, news_score REAL, headlines INTEGER NOT NULL, final TEXT NOT NULL,
    saved_at TEXT NOT NULL, late INTEGER NOT NULL, PRIMARY KEY (date, ticker))"""


def locks_at(session: str) -> datetime:
    """The next weekday's open. On an exchange holiday the calls simply lock a day early."""
    day = datetime.fromisoformat(session).date() + timedelta(days=1)
    while day.weekday() >= 5:
        day += timedelta(days=1)
    return datetime.combine(day, MARKET_OPEN, IST)


def news_for(news: pd.DataFrame, session: str, previous: str) -> pd.DataFrame:
    """
    Headlines that count for the calls made after `session`: published since the
    previous calls were locked, and seen by us before these are.
    """
    return news[(news["published"] >= locks_at(previous)) & (news["first_seen"] < locks_at(session))]


class Diary:
    def __init__(self, path: Path = DB_FILE):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._open() as db:
            db.execute(SCHEMA)

    @contextmanager
    def _open(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            with db:
                yield db
        finally:
            db.close()

    def update(self, days: pd.DataFrame, news: pd.DataFrame, sessions: list[str], now: datetime):
        """
        Write or refresh the calls of every session that is not locked yet.

        `days` has Date, ticker, signal and probabilities; `sessions` are the
        complete sessions in order.
        """
        with self._open() as db:
            have = {d for (d,) in db.execute("SELECT DISTINCT date FROM calls")}
            for previous, session in zip(sessions, sessions[1:]):
                late = now >= locks_at(session)
                if session < FIRST_DAY or (late and session in have):
                    continue
                day = days[days["Date"] == session]
                scores = stock_scores(news_for(news, session, previous), ["symbol"]).set_index("symbol")
                rows = []
                for r in day[["ticker", "signal", *P_COLS]].itertuples(index=False):
                    symbol = r.ticker.removesuffix(".NS")
                    score, count = (scores.loc[symbol] if symbol in scores.index else (None, 0))
                    rows.append((session, r.ticker, r.signal, r.p_sell, r.p_hold, r.p_buy, score, int(count),
                                 decide(r.signal, score), now.isoformat(timespec="seconds"), int(late)))
                # "late" days were skipped above if already present, so this only replaces unlocked ones
                db.executemany(f"INSERT OR REPLACE INTO calls ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})", rows)

    def calls(self, session: str | None = None) -> pd.DataFrame:
        with self._open() as db:
            where, values = ("WHERE date = ?", (session,)) if session else ("", ())
            return pd.read_sql(f"SELECT * FROM calls {where} ORDER BY date, ticker", db, params=values)

    def results(self, prices: pd.DataFrame) -> list[dict]:
        """Per day, newest first: how many calls were right once 5 sessions have passed."""
        calls = self.calls()
        if calls.empty:
            return []
        recent = prices[prices["Date"] >= calls["date"].min()].sort_values(["ticker", "Date"])
        labels = pd.concat([label_stock(g) for _, g in recent.groupby("ticker")])[["Date", "ticker", "label"]]
        labels["date"] = labels["Date"].dt.strftime("%Y-%m-%d")
        table = calls.merge(labels[["date", "ticker", "label"]], on=["date", "ticker"], how="left")
        out = []
        for date, day in table.groupby("date", sort=False):
            known = day.dropna(subset=["label"])
            right = {c: int((known[c].map(CODE) == known["label"]).sum()) for c in ("market", "final")}
            out.append({"date": date, "saved_at": day["saved_at"].max(), "late": bool(day["late"].any()), "calls": len(day),
                        "locked": datetime.now(IST) >= locks_at(date), "changed_by_news": int((day["market"] != day["final"]).sum()),
                        "known": len(known), "market_right": right["market"], "final_right": right["final"]})
        return out[::-1]
