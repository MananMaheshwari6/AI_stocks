"""The news model must tag the right company, never use a price it could not have known, and not leak test headlines."""

import pandas as pd
import pytest

from news_model import config, prices
from news_model.clean_news import build, describes_move
from news_model.companies import find
from news_model.lists import is_plain_list


@pytest.mark.parametrize("headline, date, symbols", [
    ("Infosys Q2 profit rises 5%", "2024-10-17", {"INFY"}),
    ("SBI Life Q1 profit up", "2024-07-20", {"SBILIFE"}),
    ("Claim ITC refund before March", "2024-01-05", set()),
    ("Trent Boult takes five wickets", "2024-01-05", set()),
    ("Airtel gains as Reliance cuts prices", "2024-01-05", {"BHARTIARTL", "RELIANCE"}),
])
def test_company_tags(headline, date, symbols):
    assert set(find(headline, pd.Timestamp(date))) == symbols


def test_price_move_headlines():
    assert describes_move("Infosys shares jump 5%")
    assert not describes_move("Infosys Q2 profit rises 5%")


def test_only_lists_without_direction_count_as_plain():
    assert is_plain_list("Stocks to watch: Infosys, SBI, ITC")
    assert not is_plain_list("Stocks in focus: Infosys jumps 5%, SBI falls")
    assert not is_plain_list("Infosys wins $2 billion deal")


def test_news_model_is_unchanged():
    import hashlib
    import json
    manifest = json.loads((config.MODEL_DIR / "manifest.json").read_text())
    for name, expected in manifest["sha256"].items():
        path = config.MODEL_DIR / name
        if not path.exists():
            pytest.skip("the weights are not stored in git")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name


def test_reposts_are_dropped_but_later_stories_are_kept():
    rows = [("2024-01-01", "Infosys wins big deal"), ("2024-01-03", "Infosys Wins Big Deal!"),
            ("2024-06-01", "Infosys wins big deal")]
    raw = pd.DataFrame([{"date": pd.Timestamp(d), "source": "x", "headline": h, "url": ""} for d, h in rows])
    assert build(raw)["date"].astype(str).tolist() == ["2024-01-01", "2024-06-01"]


@pytest.fixture()
def market(tmp_path, monkeypatch):
    """Two stocks, Thursday to Wednesday; only A's prices move."""
    days = pd.to_datetime(["2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09", "2024-01-10"])
    a = pd.DataFrame({"Date": days, "ticker": "A.NS", "Open": [100, 100, 110, 120, 130.], "Close": [100, 105, 121, 120, 130.]})
    b = a.assign(ticker="B.NS", Open=100., Close=100.)
    table = pd.concat([a, b]).assign(volatility_21d=0.01)
    table["return_1d"] = table.groupby("ticker")["Close"].pct_change()
    table.to_csv(tmp_path / "nifty50_features.csv", index=False)
    monkeypatch.setattr(prices, "PROCESSED", tmp_path)
    return prices.stock_returns()


def test_news_is_traded_at_the_next_open(market):
    # Friday, Saturday and Sunday news can all first be traded at Monday's open (110 -> 121 is +10%)
    news = pd.DataFrame({"date": pd.to_datetime(["2024-01-05", "2024-01-06", "2024-01-07"]), "symbol": "A"})
    joined = prices.attach(news, market)
    assert (joined["session"] == pd.Timestamp("2024-01-05")).all()
    assert joined["next_day"].tolist() == pytest.approx([0.05] * 3)         # relative to the two-stock average
    assert joined["same_day"].isna().tolist() == [False, True, True]


@pytest.mark.skipif(not config.SENTFIN_FILE.exists(), reason="SEntFiN is not downloaded")
def test_no_story_is_in_two_splits():
    from news_model.sentiment_data import load, story_key
    data = load()
    assert data.groupby(data["headline"].map(story_key))["split"].nunique().max() == 1
    assert set(data["split"]) == {"train", "val", "test"}


def test_live_feed_keeps_indian_time_and_skips_unusable_items():
    from news_model.live_news import parse
    feed = b"""<rss><channel>
      <item><title>Infosys wins $2 billion deal</title><pubDate>Thu, 10 Dec 2026 20:00:00 +0000</pubDate><link>https://example.com/a</link></item>
      <item><title>Headline without any time</title><link>https://example.com/b</link></item>
      <item><title>Headline with a harmful link</title><pubDate>Thu, 10 Dec 2026 20:00:00 +0000</pubDate><link>javascript:x</link></item>
      <item><title>Headline from the future</title><pubDate>Sat, 12 Dec 2026 10:00:00 +0530</pubDate></item>
    </channel></rss>"""
    rows = parse(feed, "x", pd.Timestamp("2026-12-11 09:00", tz="Asia/Kolkata"))
    assert [r["headline"] for r in rows] == ["Infosys wins $2 billion deal"]
    assert str(rows[0]["published"]) == "2026-12-11 01:30:00+05:30"
