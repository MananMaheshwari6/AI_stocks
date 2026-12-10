"""
Saved simulator accounts (SQLite).

A LIVE account starts now and moves forward by itself: `advance()` processes
every finished session it has not seen yet. Cash, holdings and orders are saved
with each session in one transaction, so the program can be closed at any time.
After days or weeks off it catches up, using for each day only that day's data.

A REPLAY account runs over past sessions once, from a date the user picks.

An account follows the market model alone ("market") or the final call that
also uses news ("news"). News keeps arriving until the market opens, so a news
account revises its waiting orders until then. News accounts can only be live:
we did not collect news with exact times in the past.
"""

import json
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, time, timezone
from pathlib import Path

from market_model.fetch_live import IST, last_expected_session
from paper_trading.engine import Bar, Rules, State, redecide, step
from paper_trading.metrics import all_stocks_return, summarise
from paper_trading.sessions import FIRST_HONEST_DAY

MARKET_OPEN = time(9, 15)
Sessions = dict[str, dict[str, Bar]]

SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, mode TEXT NOT NULL,
    capital REAL NOT NULL, start TEXT NOT NULL, created TEXT NOT NULL,
    rules TEXT NOT NULL, state TEXT NOT NULL, nifty_close REAL);
CREATE TABLE IF NOT EXISTS days (
    account INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE, date TEXT NOT NULL,
    value REAL NOT NULL, cash REAL NOT NULL, nifty REAL NOT NULL, all_stocks REAL NOT NULL,
    holdings TEXT NOT NULL, PRIMARY KEY (account, date));
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT, account INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    date TEXT NOT NULL, ticker TEXT NOT NULL, side TEXT NOT NULL, shares REAL NOT NULL,
    price REAL NOT NULL, fees REAL NOT NULL, profit REAL, why TEXT NOT NULL);
"""


def live_start(now: datetime, sessions: Sessions) -> str:
    """
    The first session a new live account may read (`now` is in IST).

    Before the open, that is the last finished session: its orders fill at
    today's open, which nobody knows yet. After the open it is today, so the
    first orders fill at the next open. If our prices are behind, catching up
    would trade at prices already known, so it also waits for today's close.
    """
    market_opened = now.weekday() < 5 and now.time() >= MARKET_OPEN
    up_to_date = max(sessions) >= str(last_expected_session(now).date())
    return str(now.date()) if market_opened or not up_to_date else max(sessions)


class Accounts:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._writing = threading.Lock()
        with self._open() as db:
            db.executescript(SCHEMA)
            columns = {c["name"] for c in db.execute("PRAGMA table_info(accounts)")}
            if "uses" not in columns:        # made before news accounts existed
                db.execute("ALTER TABLE accounts ADD COLUMN uses TEXT NOT NULL DEFAULT 'market'")
                db.execute("ALTER TABLE accounts ADD COLUMN twin INTEGER")

    @contextmanager
    def _open(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:                    # commit, or roll everything back on an error
                yield db
        finally:
            db.close()

    # ---------- changing accounts ----------
    def create(self, name: str, mode: str, capital: float, sessions: Sessions, nifty: dict[str, float],
               start: str | None = None, now: datetime | None = None, rules: Rules = Rules(),
               uses: str = "market") -> int:
        if uses == "news" and mode != "live":
            raise ValueError("A run that uses news can only be live")
        now = now or datetime.now(IST)
        if mode == "live":
            start = live_start(now, sessions)
        elif not start or start < FIRST_HONEST_DAY or start > max(sessions):
            raise ValueError(f"A replay must start between {FIRST_HONEST_DAY} and {max(sessions)}")
        with self._writing, self._open() as db:
            account = db.execute(
                "INSERT INTO accounts (name, mode, capital, start, created, rules, state, uses) VALUES (?,?,?,?,?,?,?,?)",
                (name, mode, capital, start, now.astimezone(timezone.utc).isoformat(timespec="seconds"),
                 json.dumps(asdict(rules)), json.dumps(State(cash=capital).to_dict()), uses)).lastrowid
            self._advance(db, account, sessions, nifty)
        return account

    def create_pair(self, capital: float, sessions: Sessions, with_news: Sessions, nifty: dict[str, float],
                    now: datetime | None = None) -> list[int]:
        """Two live runs that differ only in using news, so the gap between them is what news adds."""
        now = now or datetime.now(IST)
        pair = [self.create("Market model only", "live", capital, sessions, nifty, now=now),
                self.create("Market model + news", "live", capital, with_news, nifty, now=now, uses="news")]
        with self._writing, self._open() as db:
            db.executemany("UPDATE accounts SET twin = ? WHERE id = ?", [pair[::-1], pair])
        return pair

    def advance(self, sessions: Sessions, nifty: dict[str, float], with_news: Sessions | None = None):
        """Bring every live account up to the newest session."""
        with self._writing, self._open() as db:
            for row in db.execute("SELECT id, uses FROM accounts WHERE mode = 'live'").fetchall():
                if row["uses"] == "market":
                    self._advance(db, row["id"], sessions, nifty)
                elif with_news is not None:
                    self._advance(db, row["id"], with_news, nifty)

    def delete(self, account: int) -> bool:
        with self._writing, self._open() as db:
            return db.execute("DELETE FROM accounts WHERE id = ?", (account,)).rowcount > 0

    @staticmethod
    def _advance(db: sqlite3.Connection, account: int, sessions: Sessions, nifty: dict[str, float]):
        row = db.execute("SELECT * FROM accounts WHERE id = ?", (account,)).fetchone()
        state, rules = State.from_dict(json.loads(row["state"])), Rules(**json.loads(row["rules"]))
        last = db.execute("SELECT * FROM days WHERE account = ? ORDER BY date DESC LIMIT 1", (account,)).fetchone()
        nifty_value, all_value = (last["nifty"], last["all_stocks"]) if last else (row["capital"], row["capital"])
        nifty_close, first = row["nifty_close"], last is None
        if row["uses"] == "news" and state.last_session in sessions:
            redecide(state, sessions[state.last_session], rules)    # news since the last update may change the orders

        for date, bars in sessions.items():
            if date < row["start"] or (state.last_session and date <= state.last_session):
                continue
            trades = step(state, date, bars, rules)
            # Both yardsticks start at the first close, when the account starts too
            close = nifty.get(date, nifty_close)
            if not first:
                all_value *= 1 + all_stocks_return(bars)
                if close and nifty_close:
                    nifty_value *= close / nifty_close
            nifty_close, first = close or nifty_close, False

            holdings = [[p.ticker, round(p.shares, 4), round(p.entry_price, 2), p.entry_date, round(p.close, 2),
                         round(p.shares * p.close - p.cost, 2)] for p in state.positions.values()]
            db.execute("INSERT INTO days VALUES (?,?,?,?,?,?,?)",
                       (account, date, state.equity, state.cash, nifty_value, all_value, json.dumps(holdings)))
            db.executemany(
                "INSERT INTO trades (account, date, ticker, side, shares, price, fees, profit, why) "
                f"VALUES ({account}, :date, :ticker, :side, :shares, :price, :fees, :profit, :why)", trades)
        db.execute("UPDATE accounts SET state = ?, nifty_close = ? WHERE id = ?",
                   (json.dumps(state.to_dict()), nifty_close, account))

    # ---------- reading ----------
    def list(self) -> list[dict]:
        with self._open() as db:
            ids = [r["id"] for r in db.execute("SELECT id FROM accounts ORDER BY id DESC")]
            return [self._read(db, i, detail=False) for i in ids]

    def get(self, account: int) -> dict | None:
        with self._open() as db:
            return self._read(db, account, detail=True)

    @staticmethod
    def _read(db: sqlite3.Connection, account: int, detail: bool) -> dict | None:
        row = db.execute("SELECT * FROM accounts WHERE id = ?", (account,)).fetchone()
        if row is None:
            return None
        days = db.execute("SELECT * FROM days WHERE account = ? ORDER BY date", (account,)).fetchall()
        trades = [dict(t) for t in db.execute(
            "SELECT date, ticker, side, shares, price, fees, profit, why FROM trades WHERE account = ? ORDER BY id",
            (account,))]
        capital = row["capital"]
        summary = summarise(capital, [d["value"] for d in days],
                            [1 - d["cash"] / d["value"] for d in days], trades)
        for key in ("nifty", "all_stocks"):
            summary[f"{key}_return"] = days[-1][key] / capital - 1 if days else 0.0
        out = {"id": row["id"], "name": row["name"], "mode": row["mode"], "capital": capital, "start": row["start"],
               "uses": row["uses"], "twin": row["twin"], "created": row["created"], "sessions": len(days), "last_session": days[-1]["date"] if days else None,
               "summary": summary}
        if detail:
            state = State.from_dict(json.loads(row["state"]))
            symbol = lambda t: t.removesuffix(".NS")  # noqa: E731
            out["rules"] = json.loads(row["rules"])
            out["days"] = [{"date": d["date"], "value": round(d["value"], 2), "cash": round(d["cash"], 2),
                            "nifty": round(d["nifty"], 2), "all_stocks": round(d["all_stocks"], 2),
                            "holdings": [[symbol(h[0]), *h[1:]] for h in json.loads(d["holdings"])]} for d in days]
            out["trades"] = [{**t, "ticker": symbol(t["ticker"])} for t in trades]
            out["next_orders"] = (
                [{"side": "SELL", "ticker": symbol(t), "why": why} for t, why in state.sells.items()]
                + [{"side": "BUY", "ticker": symbol(b["ticker"]), "why": b["why"]} for b in state.buys])
        return out
