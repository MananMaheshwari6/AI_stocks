"""
Labelled headlines for the sentiment model.

SEntFiN gives one label per company IN a headline, because the same news can be
good for one and bad for another ("Airtel gains as Vodafone Idea loses users").
Each row here is therefore (headline, company, label).
"""

import ast
import re

import numpy as np
import pandas as pd

from news_model import config
from news_model.companies import find

SEED = 42


def story_key(headline: str) -> str:
    """Near-identical headlines ("X up 2%", "X up 3%") share a key, so they stay in one split."""
    return re.sub(r"[^a-z]+", " ", headline.lower()).strip()


def load() -> pd.DataFrame:
    raw = pd.read_csv(config.SENTFIN_FILE)
    rows = []
    for title, decisions in zip(raw["Title"], raw["Decisions"]):
        try:
            labels = ast.literal_eval(decisions)
        except (ValueError, SyntaxError):       # 13 rows with broken quoting
            continue
        rows += [(title.strip(), entity.strip(), label) for entity, label in labels.items()]
    df = pd.DataFrame(rows, columns=["headline", "entity", "label"]).drop_duplicates()
    # The same headline and company labelled in two ways cannot be learned from
    df = df[df.groupby(["headline", "entity"])["label"].transform("nunique") == 1].copy()
    df["y"] = df["label"].map(config.LABELS.index)
    df["nifty50"] = [bool(find(e)) for e in df["entity"]]
    df["mixed"] = df.groupby("headline")["label"].transform("nunique") > 1
    return _split(df).reset_index(drop=True)


def _split(df: pd.DataFrame) -> pd.DataFrame:
    """70% train, 10% validation, 20% test, by story."""
    keys = df["headline"].map(story_key)
    stories = np.random.default_rng(SEED).permutation(keys.unique())
    a, b = int(0.7 * len(stories)), int(0.8 * len(stories))
    part = {k: "train" if i < a else "val" if i < b else "test" for i, k in enumerate(stories)}
    return df.assign(split=keys.map(part))


def load_recent(number: int) -> pd.DataFrame:
    """
    250 NIFTY 50 headlines from 2024-2026, labelled by an AI assistant before any model was run on them.

    Set 1 showed that the first version misread lists ("Stocks to watch: ..."),
    so set 2 was drawn and labelled before that was fixed. Only set 2 is a fresh test.
    """
    df = pd.read_csv(config.NEWS / f"recent_nifty50_labels_{number}.csv", encoding="utf-8-sig")
    return df.rename(columns={"name": "entity"}).assign(y=lambda d: d["label"].map(config.LABELS.index))
