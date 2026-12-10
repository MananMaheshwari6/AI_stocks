"""
Collect today's NIFTY 50 headlines from the publishers' public RSS feeds and score them.

Feeds only hold the last day or two, so run this regularly to build a history.
Headlines are kept in data/news/live_raw.parquet with two times (IST): when the
publisher says it appeared, and when we first saw it. Use first_seen in any
prediction test: live blogs rewrite their headline through the day, so one
"published" at 07:08 can already contain the closing prices.

Usage:
    .venv/Scripts/python -m news_model.live_news              # collect, score, print
    python -m news_model.live_news --collect-only             # no model needed
"""

import argparse
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime

import httpx
import pandas as pd

from market_model.fetch_live import IST
from news_model import config
from news_model.clean_news import build, key, tidy

RAW_FILE = config.NEWS / "live_raw.parquet"
SCORED_FILE = config.NEWS / "live_scored.parquet"
COLUMNS = ["first_seen", "published", "date", "source", "headline", "url"]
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
        headline = tidy(item.findtext("title") or "")
        try:
            published = pd.Timestamp(parsedate_to_datetime(item.findtext("pubDate") or ""))
        except ValueError:
            continue
        if published.tzinfo is None:
            continue
        published = published.tz_convert(IST)
        if len(headline) >= 15 and published <= now + pd.Timedelta(minutes=5):
            rows.append({"first_seen": now, "published": published, "date": published.tz_localize(None).normalize(), "source": source,
                         "headline": headline, "url": (item.findtext("link") or "").strip()})
    return rows


def download() -> pd.DataFrame:
    rows, now = [], pd.Timestamp.now(IST)
    with httpx.Client(headers={"User-Agent": "rss-reader/1.0"}, timeout=20, follow_redirects=True) as client:
        for source, urls in FEEDS.items():
            for url in urls:
                try:
                    rows += parse(client.get(url).raise_for_status().content, source, now)
                except (httpx.HTTPError, ET.ParseError) as error:      # one broken feed must not stop the others
                    print(f"{source}: skipped ({type(error).__name__})")
    return pd.DataFrame(rows, columns=COLUMNS)


def collect() -> pd.DataFrame:
    """Add new headlines to the saved ones; returns one row per (headline, company)."""
    new = download()
    if RAW_FILE.exists():
        new = pd.concat([pd.read_parquet(RAW_FILE), new], ignore_index=True)
    if new.empty:
        raise SystemExit("No headlines could be collected.")
    raw = new.sort_values(["first_seen", "published"]).assign(key=lambda d: d["headline"].map(key))
    raw = raw.drop_duplicates(["source", "key"]).drop(columns="key").reset_index(drop=True)
    config.NEWS.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(RAW_FILE, index=False)
    table = build(raw)
    print(f"{len(raw)} headlines saved, {table['headline'].nunique()} of them name a NIFTY 50 company")
    return table.sort_values("published", ignore_index=True)


def score(table: pd.DataFrame) -> pd.DataFrame:
    from news_model.sentiment import SentimentModel

    p = SentimentModel(config.MODEL_DIR).predict_proba(table["headline"], table["name"])
    table = table.assign(**{label: p[:, i] for i, label in enumerate(config.LABELS)})
    return table.assign(sentiment=[config.LABELS[i] for i in p.argmax(1)], score=p[:, 2] - p[:, 0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect-only", action="store_true")
    table = collect()
    if parser.parse_args().collect_only:
        return
    table = score(table)
    table.to_parquet(SCORED_FILE, index=False)
    for row in table.tail(40).itertuples():
        print(f"{row.published:%d %b %H:%M}  {row.sentiment:8} {row.score:+.2f}  {row.symbol:11} {row.headline}")


if __name__ == "__main__":
    main()
