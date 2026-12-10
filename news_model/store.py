"""
Live headlines and their sentiment, in one SQLite file.

`first_seen` is when WE first had the headline. Decisions use only that time,
because publishers rewrite live-blog headlines after the publish time they show.
All times are stored in UTC.
"""

import sqlite3
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from market_model.fetch_live import IST
from news_model import config
from news_model.clean_news import key

DB_FILE = config.NEWS / "live.db"
REPOST_DAYS = 5           # the same words again within this time are not new information
SCHEMA = """
CREATE TABLE IF NOT EXISTS headlines (
    id INTEGER PRIMARY KEY, first_seen TEXT NOT NULL, published TEXT NOT NULL, source TEXT NOT NULL,
    headline TEXT NOT NULL, url TEXT NOT NULL, key TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS headline_key ON headlines (key);
CREATE TABLE IF NOT EXISTS companies (
    headline INTEGER NOT NULL REFERENCES headlines(id), symbol TEXT NOT NULL, name TEXT NOT NULL,
    negative REAL, neutral REAL, positive REAL, PRIMARY KEY (headline, symbol));
CREATE TABLE IF NOT EXISTS runs (finished TEXT NOT NULL, new INTEGER NOT NULL, failed TEXT NOT NULL);
"""


def utc(t) -> str:
    return pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S")


class Store:
    def __init__(self, path: Path = DB_FILE):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.open() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def open(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            with db:
                yield db
        finally:
            db.close()

    def add(self, rows: list[dict], now: pd.Timestamp) -> int:
        """Save headlines not seen in the last few days, with the companies they name. Returns how many were new."""
        from news_model.companies import find
        new = 0
        with self.open() as db:
            for r in sorted(rows, key=lambda r: r["published"]):
                k = key(r["headline"])
                recent = utc(now - pd.Timedelta(days=REPOST_DAYS))
                if db.execute("SELECT 1 FROM headlines WHERE key = ? AND first_seen > ?", (k, recent)).fetchone():
                    continue
                row = db.execute("INSERT INTO headlines (first_seen, published, source, headline, url, key) VALUES (?,?,?,?,?,?)",
                                 (utc(r.get("first_seen", now)), utc(r["published"]), r["source"], r["headline"], r["url"], k)).lastrowid
                day = pd.Timestamp(r["published"]).tz_convert(IST).tz_localize(None).normalize()
                db.executemany("INSERT INTO companies (headline, symbol, name) VALUES (?,?,?)",
                               [(row, symbol, name) for symbol, name in find(r["headline"], day).items()])
                new += 1
        return new

    def finish_run(self, now: pd.Timestamp, new: int, failed: list[str]):
        with self.open() as db:
            db.execute("INSERT INTO runs VALUES (?,?,?)", (utc(now), new, ", ".join(failed)))

    def last_run(self) -> pd.Timestamp | None:
        with self.open() as db:
            found = db.execute("SELECT MAX(finished) FROM runs").fetchone()[0]
        return pd.Timestamp(found, tz="UTC") if found else None

    def unscored(self) -> pd.DataFrame:
        with self.open() as db:
            return pd.read_sql("SELECT c.headline AS id, c.symbol, c.name, h.headline FROM companies c "
                               "JOIN headlines h ON h.id = c.headline WHERE c.positive IS NULL", db)

    def save_scores(self, rows: pd.DataFrame, proba):
        with self.open() as db:
            db.executemany("UPDATE companies SET negative = ?, neutral = ?, positive = ? WHERE headline = ? AND symbol = ?",
                           [(*map(float, p), int(i), s) for p, i, s in zip(proba, rows["id"], rows["symbol"])])

    def count(self) -> int:
        with self.open() as db:
            return db.execute("SELECT COUNT(*) FROM headlines").fetchone()[0]

    def scored(self, since: pd.Timestamp | None = None) -> pd.DataFrame:
        """One row per (headline, company) with a sentiment, newest first. Times are in IST."""
        with self.open() as db:
            d = pd.read_sql("SELECT h.id, h.first_seen, h.published, h.source, h.headline, h.url, c.symbol, c.name, "
                            "c.negative, c.neutral, c.positive FROM companies c JOIN headlines h ON h.id = c.headline "
                            "WHERE c.positive IS NOT NULL AND h.first_seen >= ? ORDER BY h.published DESC, h.id DESC, c.symbol",
                            db, params=(utc(since) if since is not None else "",))
        for column in ("first_seen", "published"):
            d[column] = pd.to_datetime(d[column], utc=True).dt.tz_convert(IST)
        d["score"] = (d["positive"] - d["negative"]).astype(float)
        return d
