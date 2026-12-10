"""Live news for the API: starts the collector when it is overdue and shapes headlines for the website."""

import logging
import subprocess
from datetime import datetime, timedelta

import pandas as pd

from market_model.config import ROOT
from market_model.fetch_live import IST
from news_model import config
from news_model.store import Store

log = logging.getLogger("uvicorn.error")
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"     # the news model needs packages the API does not
OVERDUE = timedelta(minutes=35)                        # the Windows task normally runs every 30
RETRY = timedelta(minutes=10)
SOURCE_NAMES = {"economictimes": "The Economic Times", "mint": "Mint", "businessline": "BusinessLine",
                "businessstandard": "Business Standard", "cnbctv18": "CNBC-TV18", "ndtvprofit": "NDTV Profit"}


class News:
    def __init__(self, store: Store):
        self.store = store
        self.started: datetime | None = None

    def collect_if_overdue(self):
        now, last = datetime.now(IST), self.store.last_run()
        if (last is not None and now - last < OVERDUE) or (self.started and now - self.started < RETRY):
            return
        self.started = now
        if not PYTHON.exists() or not (config.MODEL_DIR / "model.safetensors").exists():
            log.warning("News cannot be collected: the .venv folder or the news model is missing")
            return
        subprocess.Popen([str(PYTHON), "-X", "utf8", "-m", "news_model.live_news"], cwd=ROOT,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def status(self) -> dict:
        last = self.store.last_run()
        return {"updated": last.tz_convert(IST).isoformat() if last is not None else None, "collected": self.store.count()}

    def latest(self, symbol: str | None = None, limit: int = 200) -> list[dict]:
        """Newest headlines, each with the sentiment for every company it names."""
        rows = self.store.scored(since=pd.Timestamp.now(IST) - pd.Timedelta(days=30))
        if symbol:
            rows = rows[rows["symbol"] == symbol]
        items = []
        for _, h in rows.groupby("id", sort=False):
            first = h.iloc[0]
            items.append({"id": int(first["id"]), "headline": first["headline"], "url": first["url"],
                          "source": SOURCE_NAMES.get(first["source"], first["source"]), "published": first["published"].isoformat(),
                          "companies": [self._company(c) for c in h.itertuples()]})
            if len(items) == limit:
                break
        return items

    @staticmethod
    def _company(c) -> dict:
        p = {"negative": c.negative, "neutral": c.neutral, "positive": c.positive}
        mood = max(p, key=p.get)
        return {"symbol": c.symbol, "sentiment": mood, "certainty": round(float(p[mood]), 4)}
