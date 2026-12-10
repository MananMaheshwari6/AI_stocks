"""
Build one clean table of NIFTY 50 headlines from the raw news files.

Output columns: date (publication day, no time is available), source, headline,
url, symbol, name (as written in the headline), companies (how many NIFTY 50
companies the headline names), describes_move ("shares jump 5%").

Usage:
    python -m news_model.clean_news
"""

import html
import re

import pandas as pd

from news_model import config
from news_model.companies import find

# The price move is the news: such a headline says nothing that is not already in the price
MOVE_WORDS = (r"jump|surge|soar|rise|rising|rose|gain|fall|fell|drop|slump|tank|plunge|rall(?:y|ies)|zoom|slip|crash|"
              r"climb|slide|tumble|decline|dip|shed|sheds|advance|rebound|spurt|end|close|trade|hit")
DESCRIBES_MOVE = re.compile(
    rf"\b(?:shares?|stocks?|scrip|m-?cap|market cap)\b.*\b(?:{MOVE_WORDS})s?\b"
    rf"|\b(?:{MOVE_WORDS})s?\b.*\b\d[\d.]*\s?(?:%|per ?cent|pc)"
    r"|52-week (?:high|low)|(?:all-time|record|lifetime) (?:high|low)|top (?:gainer|loser|drag)|upper circuit|lower circuit",
    re.IGNORECASE)
RESULTS = re.compile(r"\b(?:Q[1-4]|quarter|profit|revenue|net loss|PAT|EBITDA|sales|margins?|AUM|NII)\b", re.IGNORECASE)


def describes_move(headline: str) -> bool:
    """True for "X shares jump 5%", False for "X Q2 profit rises 5%", which is real news."""
    if re.search(r"\b(?:shares?|stocks?|scrip)\b", headline, re.IGNORECASE):
        return bool(DESCRIBES_MOVE.search(headline))
    return bool(DESCRIBES_MOVE.search(headline)) and not RESULTS.search(headline)


def tidy(text: str) -> str:
    text = html.unescape(html.unescape(text))
    return re.sub(r"\s+", " ", text).strip(" |-")


def key(headline: str) -> str:
    """The same story reposted with other punctuation or capitals gets the same key."""
    return re.sub(r"[^a-z0-9]+", " ", headline.lower()).strip()


def load_raw() -> pd.DataFrame:
    parts = []
    for source in config.SOURCES:
        d = pd.read_csv(config.SIX_YEAR / f"{source}.csv", dtype=str, usecols=["date", "title", "url"],
                        on_bad_lines="skip")
        parts.append(d.assign(source=source))
    df = pd.concat(parts, ignore_index=True).dropna(subset=["date", "title"])
    df["date"] = pd.to_datetime(df["date"], errors="coerce", format="mixed", utc=True).dt.tz_localize(None).dt.normalize()
    df["headline"] = df["title"].map(tidy)
    df = df[df["date"].between(config.NEWS_START, config.NEWS_END) & (df["headline"].str.len() >= 15)]
    return df[["date", "source", "headline", "url"]]


def build(df: pd.DataFrame) -> pd.DataFrame:
    # Keep the earliest copy of a story; a repost within 5 days is not new information
    df = df.assign(key=df["headline"].map(key)).sort_values(["key", "date", "source"])
    gap = df.groupby("key")["date"].diff()
    df = df[gap.isna() | (gap > pd.Timedelta(days=5))].drop(columns="key")

    found = [find(h, d) for h, d in zip(df["headline"], df["date"])]
    df = df.assign(match=[list(f.items()) for f in found], companies=[len(f) for f in found])
    df = df[df["companies"] > 0].explode("match", ignore_index=True)
    df["symbol"], df["name"] = df["match"].str[0], df["match"].str[1]
    df["describes_move"] = df["headline"].map(describes_move)
    return df.drop(columns="match").sort_values(["date", "symbol", "headline"], ignore_index=True)


def main():
    raw = load_raw()
    table = build(raw)
    table.to_parquet(config.HEADLINES_FILE, index=False)
    print(f"{len(raw):,} articles -> {len(table):,} (headline, company) rows, "
          f"{table['headline'].nunique():,} headlines, {table['symbol'].nunique()} companies")
    print("Rows per year:", table.groupby(table["date"].dt.year).size().to_dict())
    per_company = table.groupby("symbol").size().sort_values()
    print("Fewest:", per_company.head(8).to_dict(), "\nMost:", per_company.tail(8).to_dict())
    print(f"Only describe a price move: {table['describes_move'].mean():.1%}")


if __name__ == "__main__":
    main()
