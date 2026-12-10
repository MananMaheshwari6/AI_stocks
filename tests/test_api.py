import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend import main
from backend.news import News
from decision_layer.diary import Diary
from market_model.features import load_raw
from market_model.fetch_live import last_expected_session
from news_model.store import Store
from paper_trading.accounts import Accounts


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """The API on saved prices: no lifespan, so nothing is downloaded. Accounts go to a temporary file."""
    folder = tmp_path_factory.mktemp("db")
    main.service.accounts = Accounts(folder / "test.db")
    main.service.diary = Diary(folder / "diary.db")
    main.service.news = News(Store(folder / "news.db"))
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


def test_simulator_round_trip(client):
    new = {"name": "Test", "mode": "replay", "capital": 100000, "start": "2026-01-01"}
    account = client.post("/api/simulator", json=new).json()["id"]
    assert client.get("/api/simulator").json()["accounts"][0]["id"] == account
    body = client.get(f"/api/simulator/{account}").json()
    assert body["days"] and body["trades"] and body["last_session"] == "2026-09-23"
    assert client.delete(f"/api/simulator/{account}").status_code == 204
    assert client.get(f"/api/simulator/{account}").status_code == 404


@pytest.mark.parametrize("change", [{"capital": 5}, {"mode": "real"}, {"start": "2020-01-01"}, {"name": ""}])
def test_simulator_rejects_bad_input(client, change):
    new = {"name": "Test", "mode": "replay", "capital": 100000, "start": "2026-01-01", **change}
    assert client.post("/api/simulator", json=new).status_code == 422


def test_final_calls_before_news_collection_started(client):
    body = client.get("/api/decisions").json()
    assert body["session"] == "2026-09-23" and body["stocks"] == []     # the diary starts on 10 December 2026


def test_news_is_empty_but_works_without_headlines(client):
    body = client.get("/api/news").json()
    assert body["items"] == [] and body["updated"] is None


def test_model_report_includes_news_and_combination(client):
    body = client.get("/api/model").json()
    assert body["combined"]["final_accuracy"] < body["combined"]["market_accuracy"]
    assert body["news"]["accuracy"]["ours"] > body["news"]["accuracy"]["finbert"] and body["diary"] == []
