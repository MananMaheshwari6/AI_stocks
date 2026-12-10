import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend import main
from backend.service import last_expected_session
from market_model.features import load_raw


@pytest.fixture(scope="module")
def client():
    """The API on saved prices: no lifespan, so nothing is downloaded."""
    market = load_raw()
    for name in ("ohlcv", "index", "vix"):
        market[name] = market[name][market[name]["Date"] <= "2026-09-23"]
    main.service._use(market)
    return TestClient(main.app)


def test_overview_lists_all_50_stocks(client):
    body = client.get("/api/stocks").json()
    assert len(body["stocks"]) == 50 and body["as_of"] == "2026-09-23"
    for s in body["stocks"]:
        assert sum(s["probabilities"].values()) == pytest.approx(1, abs=1e-3)
        assert s["probabilities"][s["signal"]] == pytest.approx(s["confidence"])


@pytest.mark.parametrize("symbol", ["RELIANCE", "reliance", "M%26M", "BAJAJ-AUTO"])
def test_stock_detail(client, symbol):
    body = client.get(f"/api/stocks/{symbol}").json()
    assert len(body["reasons"]) == 8 and len(body["history"]) == 250
    assert body["history"][-1]["close"] == body["close"]


def test_unknown_stock_is_404(client):
    assert client.get("/api/stocks/APPLE").status_code == 404


def test_model_report(client):
    body = client.get("/api/model").json()
    assert body["accuracy"] == pytest.approx(0.3987, abs=1e-4)


@pytest.mark.parametrize("now,expected", [
    ("2026-12-10 11:00", "2026-12-09"),   # Thursday, market open
    ("2026-12-10 18:00", "2026-12-10"),   # Thursday evening
    ("2026-12-13 18:00", "2026-12-11"),   # Sunday
])
def test_last_expected_session(now, expected):
    assert last_expected_session(pd.Timestamp(now).to_pydatetime()) == pd.Timestamp(expected)
