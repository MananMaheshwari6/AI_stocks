"""Paths and dates for the news model."""

from market_model.config import MODELS, REPORTS, ROOT

NEWS = ROOT / "data" / "news"                    # third-party text: never commit it
SIX_YEAR = NEWS / "six_year"                     # huggingface.co/datasets/mveen3/Six_Year_Indian_Stock_Market_Dataset-News_and_Ticker
SENTFIN_FILE = NEWS / "sentfin" / "SEntFiN.csv"  # github.com/pyRis/SEntFiN (MIT)
HEADLINES_FILE = NEWS / "headlines.parquet"      # cleaned, one row per (headline, company)
SCORED_FILE = NEWS / "headlines_scored.parquet"

MODEL_DIR = MODELS / "news_v1"
BASE_DIR = MODEL_DIR / "work" / "sentfin_only"     # before real news headlines are added (adapt.py)
OUT = REPORTS / "news_v1"

SOURCES = ["moneycontrol", "businessstandard", "economictimes", "financialexpress"]
NEWS_START, NEWS_END = "2020-01-01", "2026-03-31"

# Same test period as the market model
TRAIN_END = "2022-12-20"
VAL_START, VAL_END = "2023-01-01", "2023-12-20"
TEST_START = "2024-01-01"

LABELS = ["negative", "neutral", "positive"]
