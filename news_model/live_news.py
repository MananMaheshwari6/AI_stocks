"""
Collect NIFTY 50 headlines from the publishers' public RSS feeds and score them.

Feeds only hold the last day or two, so this must run regularly (schedule.py
makes Windows do it every 30 minutes). Everything goes into data/news/live.db.

Usage:
    .venv/Scripts/python -m news_model.live_news
"""

import os
import sys
import time
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime

# Scoring a few headlines is quick on the processor, and leaves the graphics card free for you
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import httpx
import pandas as pd

from market_model.fetch_live import IST
from news_model import config
from news_model.clean_news import tidy
from news_model.store import Store

LOCK_FILE = config.NEWS / "collecting.lock"
LOCK_EXPIRES = 15 * 60       # seconds; a crashed run must not block the next ones
FEEDS = {
    "economictimes": ["https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
                      "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms",
                      "https://economictimes.indiatimes.com/markets/stocks/news/rssfeeds/2146843.cms"],
    "mint": ["https://www.livemint.com/rss/markets", "https://www.livemint.com/rss/companies"],
    "businessline": ["https://www.thehindubusinessline.com/markets/feeder/default.rss",
                     "https://www.thehindubusinessline.com/companies/feeder/default.rss"],
    "businessstandard": ["https://www.business-standard.com/rss/markets-106.rss",
                         "https://www.business-standard.com/rss/companies-101.rss"],
    "cnbctv18": ["https://www.cnbctv18.com/commonfeeds/v1/cne/rss/market.xml"],
    "ndtvprofit": ["https://feeds.feedburner.com/ndtvprofit-latest"],
}


def parse(xml: bytes, source: str, now: pd.Timestamp) -> list[dict]:
    """Headlines of one feed. Items without a usable time, or dated in the future, are skipped."""
    rows = []
    for item in ET.fromstring(xml).iter("item"):
        headline, url = tidy(item.findtext("title") or ""), (item.findtext("link") or "").strip()
        try:
            published = pd.Timestamp(parsedate_to_datetime(item.findtext("pubDate") or ""))
        except ValueError:
            continue
        # The link is shown on the website, so accept nothing but a web address
        if published.tzinfo is None or len(headline) < 15 or not url.startswith(("https://", "http://")):
            continue
        published = published.tz_convert(IST)
        if published <= now + pd.Timedelta(minutes=5):
            rows.append({"published": published, "source": source, "headline": headline, "url": url})
    return rows


def download(now: pd.Timestamp) -> tuple[list[dict], list[str]]:
    """All headlines in the feeds, and the publishers that could not be read."""
    rows, failed = [], []
    with httpx.Client(headers={"User-Agent": "rss-reader/1.0"}, timeout=20, follow_redirects=True) as client:
        for source, urls in FEEDS.items():
            for url in urls:
                try:
                    rows += parse(client.get(url).raise_for_status().content, source, now)
                except (httpx.HTTPError, ET.ParseError):       # one broken feed must not stop the others
                    failed.append(source)
    return rows, sorted(set(failed))


def score_new(store: Store) -> int:
    waiting = store.unscored()
    if len(waiting):                     # loading the model takes a few seconds, so only when needed
        from news_model.sentiment import SentimentModel
        store.save_scores(waiting, SentimentModel(config.MODEL_DIR).predict_proba(waiting["headline"], waiting["name"]))
    return len(waiting)


def collect(store: Store) -> str:
    now = pd.Timestamp.now(IST)
    rows, failed = download(now)
    new = store.add(rows, now)
    scored = score_new(store)
    if rows:                             # with no internet there was no real run; the next one tries again
        store.finish_run(now, new, failed)
    return f"{now:%d %b %H:%M}: {new} new headlines, {scored} company mentions scored" + (
        f", not available: {', '.join(failed)}" if failed else "")


def take_lock() -> bool:
    """The scheduled task and the website can both start a run; only one may work at a time."""
    config.NEWS.mkdir(parents=True, exist_ok=True)
    if LOCK_FILE.exists() and time.time() - LOCK_FILE.stat().st_mtime > LOCK_EXPIRES:
        LOCK_FILE.unlink(missing_ok=True)
    try:
        LOCK_FILE.open("x").close()
        return True
    except FileExistsError:
        return False


def main():
    if sys.stdout is None:               # started by Windows without a window: write to a file instead
        sys.stdout = sys.stderr = (config.NEWS / "collector.log").open("w", encoding="utf-8", buffering=1)
    if not take_lock():
        sys.exit("Another collection is running.")
    try:
        store = Store()
        print(collect(store))
        for r in store.scored().head(25).iloc[::-1].itertuples():
            mood = config.LABELS[max(range(3), key=lambda i: (r.negative, r.neutral, r.positive)[i])]
            print(f"{r.published:%d %b %H:%M}  {mood:8} {r.score:+.2f}  {r.symbol:11} {r.headline}")
    finally:
        LOCK_FILE.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
