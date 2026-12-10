"""The final call may only use news we had before the market opened, and must not change afterwards."""

from datetime import datetime

import pandas as pd
import pytest

from decision_layer.combine import decide, stock_scores
from decision_layer.diary import Diary, locks_at
from market_model.fetch_live import IST
from news_model.store import Store
from paper_trading.accounts import Accounts
from paper_trading.engine import Bar
from paper_trading.sessions import with_calls


def at(text):
    return pd.Timestamp(text, tz=IST)


@pytest.mark.parametrize("market, score, final", [
    ("BUY", -0.9, "HOLD"), ("BUY", 0.9, "BUY"), ("BUY", -0.3, "BUY"), ("BUY", None, "BUY"),
    ("SELL", 0.9, "HOLD"), ("SELL", -0.9, "SELL"), ("HOLD", 0.9, "HOLD"), ("HOLD", -0.9, "HOLD"),
])
def test_news_only_cancels(market, score, final):
    assert decide(market, score) == final


def test_lists_do_not_dilute_real_news():
    news = pd.DataFrame({"symbol": "SBIN", "headline": ["SBI fined", "Stocks to watch: SBI, ITC"], "score": [-0.8, 0.0]})
    assert stock_scores(news, ["symbol"]).iloc[0].tolist() == ["SBIN", -0.8, 1]


def test_calls_lock_at_the_next_weekday_open():
    assert locks_at("2026-12-10") == datetime(2026, 12, 11, 9, 15, tzinfo=IST)
    assert locks_at("2026-12-11") == datetime(2026, 12, 14, 9, 15, tzinfo=IST)      # Friday to Monday


SESSIONS = ["2026-12-09", "2026-12-10"]


def days():
    return pd.DataFrame({"Date": pd.Timestamp("2026-12-10"), "ticker": ["A.NS"], "signal": ["BUY"],
                         "p_sell": [0.2], "p_hold": [0.3], "p_buy": [0.5]})


def headline(published, first_seen, score=-0.9):
    return {"symbol": "A", "headline": "A is fined", "score": score, "published": at(published), "first_seen": at(first_seen)}


@pytest.mark.parametrize("published, first_seen, final", [
    ("2026-12-10 20:00", "2026-12-10 20:30", "HOLD"),
    ("2026-12-11 09:00", "2026-12-11 09:14", "HOLD"),
    ("2026-12-11 09:00", "2026-12-11 09:16", "BUY"),      # seen after the open
    ("2026-12-10 08:00", "2026-12-10 20:00", "BUY"),      # belongs to the previous day's calls
])
def test_only_news_known_before_the_open_counts(tmp_path, published, first_seen, final):
    diary = Diary(tmp_path / "d.db")
    diary.update(days(), pd.DataFrame([headline(published, first_seen)]), SESSIONS, at("2026-12-11 12:00"))
    call = diary.calls().iloc[0]
    assert call["final"] == final and call["late"] == 1


def test_calls_follow_news_until_the_open_and_then_stay(tmp_path):
    diary, good, bad = Diary(tmp_path / "d.db"), headline("2026-12-10 18:00", "2026-12-10 18:30", 0.9), None
    bad = headline("2026-12-11 08:00", "2026-12-11 08:10", -1.0)
    worse = pd.DataFrame([bad, bad | {"headline": "A is raided"}])
    diary.update(days(), pd.DataFrame([good]), SESSIONS, at("2026-12-10 19:00"))
    assert diary.calls().iloc[0]["final"] == "BUY"
    diary.update(days(), worse, SESSIONS, at("2026-12-11 08:30"))
    assert diary.calls().iloc[0]["final"] == "HOLD" and diary.calls().iloc[0]["late"] == 0
    saved = diary.calls()
    diary.update(days(), pd.DataFrame([good]), SESSIONS, at("2026-12-11 10:00"))
    pd.testing.assert_frame_equal(diary.calls(), saved)


def bars(signal="BUY"):
    return {"A.NS": Bar(open=100, low=99, close=100, signal=signal, p_buy=0.5, p_sell=0.2, atr=0.02, sector="IT", last_close=100)}


def test_news_before_the_open_cancels_the_order_of_the_news_run_only(tmp_path):
    accounts = Accounts(tmp_path / "s.db")
    first, nifty = {"2026-12-10": bars()}, {"2026-12-10": 100.0, "2026-12-11": 100.0}
    market, news = accounts.create_pair(100_000, first, first, nifty, now=at("2026-12-10 18:00").to_pydatetime())
    assert accounts.get(news)["next_orders"] and accounts.get(news)["twin"] == market

    calls = pd.DataFrame([{"date": "2026-12-10", "ticker": "A.NS", "final": "HOLD", "p_buy": 0.5, "p_sell": 0.2}])
    accounts.advance(first, nifty, with_calls(first, calls))             # bad news during the evening
    assert accounts.get(market)["next_orders"] and not accounts.get(news)["next_orders"]
    second = first | {"2026-12-11": bars("HOLD")}
    accounts.advance(second, nifty, with_calls(second, calls))
    assert len(accounts.get(market)["trades"]) == 1 and not accounts.get(news)["trades"]


def test_a_news_run_cannot_replay_the_past(tmp_path):
    with pytest.raises(ValueError):
        Accounts(tmp_path / "s.db").create("x", "replay", 100_000, {"2026-12-10": bars()}, {}, "2026-12-10", uses="news")


def test_reposts_keep_their_first_time(tmp_path):
    store = Store(tmp_path / "n.db")
    row = {"published": at("2026-12-10 10:00"), "source": "mint", "headline": "Infosys wins $2 billion deal", "url": "https://example.com"}
    assert store.add([row], at("2026-12-10 10:30")) == 1
    assert store.add([row | {"source": "cnbctv18"}], at("2026-12-10 11:00")) == 0
    waiting = store.unscored()
    assert waiting["symbol"].tolist() == ["INFY"]
    store.save_scores(waiting, [[0.1, 0.2, 0.7]])
    saved = store.scored().iloc[0]
    assert saved["first_seen"] == at("2026-12-10 10:30") and saved["score"] == pytest.approx(0.6)
