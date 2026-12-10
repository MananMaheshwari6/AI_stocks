"""Paths and settings shared by every part of the market model."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Training snapshot (pulled 2026-09-23). Never overwritten by live downloads.
RAW = ROOT / "data" / "raw"
OHLCV_FILE = RAW / "nifty50_ohlcv_10y_clean.csv"
INDEX_FILE = RAW / "nifty50_index_10y_clean.csv"
VIX_FILE = RAW / "india_vix_10y_clean.csv"
CONSTITUENTS_FILE = RAW / "nifty50_constituents_2026-10-01.csv"

PROCESSED = ROOT / "data" / "processed"
FEATURES_FILE = PROCESSED / "nifty50_features.csv"
LABELED_FILE = PROCESSED / "nifty50_features_labeled.csv"

LIVE = ROOT / "data" / "live"        # cache of recent downloads, not in git
SIMULATOR_DB = ROOT / "data" / "simulator" / "simulator.db"   # your accounts, not in git
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

INDEX_TICKER = "^NSEI"
VIX_TICKER = "^INDIAVIX"

# Triple-barrier label
PROFIT_TARGET = 0.02
STOP_LOSS = 0.02
MAX_HORIZON = 5                      # trading days

CLASS_NAMES = ["SELL", "HOLD", "BUY"]
LABEL_MAP = {-1.0: 0, 0.0: 1, 1.0: 2}

# Chronological split; the gaps are longer than the label horizon
TRAIN_END = "2022-12-20"
VAL_START, VAL_END = "2023-01-01", "2023-12-20"
TEST_START = "2024-01-01"
