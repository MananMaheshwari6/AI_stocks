from datetime import datetime

import pytest

from market_model.features import load_raw
from market_model.predict import load_model
from paper_trading.accounts import IST, Accounts, live_start
from paper_trading.engine import Bar, Rules, State, step
from paper_trading.sessions import scored_days, settled, to_sessions

SIMPLE = Rules(cost_per_side=0.0, calm_atr=1.0, max_sector_weight=1.0)


def bar(open=100.0, low=None, close=None, signal="HOLD", atr=0.02, last_close=100.0, sector="IT", edge=0.2):
    close = open if close is None else close
    return Bar(open=open, low=min(open, close) if low is None else low, close=close, signal=signal,
               p_buy=0.3 + edge, p_sell=0.3, atr=atr, sector=sector, last_close=last_close)


# ---------- engine ----------
def test_a_decision_is_filled_at_the_next_open_not_the_same_day():
    state = State(cash=100_000)
    assert step(state, "d1", {"A": bar(signal="BUY", close=100)}, SIMPLE) == []
    trade = step(state, "d2", {"A": bar(open=103, close=110, last_close=100)}, SIMPLE)[0]
    assert (trade["side"], trade["price"], trade["shares"]) == ("BUY", 103, 97)
    assert state.equity == pytest.approx(100_000 + 97 * 7)


def held(**kw):
    state = State(cash=100_000)
    step(state, "d1", {"A": bar(signal="BUY", **kw)}, SIMPLE)
    step(state, "d2", {"A": bar()}, SIMPLE)
    return state                                  # 100 shares at 100, stop at 94


@pytest.mark.parametrize("open,expected", [(98, 94), (90, 90)])
def test_stop_loss_never_gets_a_better_price_than_the_market(open, expected):
    trade = step(held(), "d3", {"A": bar(open=open, low=89, close=91)}, SIMPLE)[0]
    assert (trade["why"], trade["price"]) == ("Stop-loss hit", expected)


def test_sell_signal_sells_at_the_next_open():
    state = held()
    assert step(state, "d3", {"A": bar(signal="SELL")}, SIMPLE) == []
    trade = step(state, "d4", {"A": bar(open=105, last_close=100)}, SIMPLE)[0]
    assert (trade["side"], trade["price"], trade["profit"]) == ("SELL", 105, pytest.approx(500))


def test_time_limit_is_skipped_while_the_signal_stays_buy():
    def days_until_order(signal):
        state = held()
        for n in range(3, 12):
            step(state, f"d{n}", {"A": bar(signal=signal)}, SIMPLE)
            if state.sells:
                return state.positions["A"].days_held
    assert days_until_order("HOLD") == 5
    assert days_until_order("BUY") is None


@pytest.mark.parametrize("new", [
    bar(open=50, close=50, last_close=50),        # Yahoo restated history after a 2:1 split
    bar(open=50, close=50, last_close=100),       # Yahoo has not restated it yet
])
def test_a_share_split_is_not_a_loss(new):
    state = held()
    assert step(state, "d3", {"A": new}, SIMPLE) == []
    assert state.positions["A"].shares == pytest.approx(200)
    assert state.equity == pytest.approx(100_000)


def test_limits_per_stock_and_sector_and_no_borrowing():
    bars = {f"S{i}": bar(signal="BUY", sector="IT" if i < 10 else f"X{i}") for i in range(30)}
    state = State(cash=1_000_000)
    for day in range(3):
        step(state, f"d{day}", bars, Rules())
    weights = {t: p.shares * p.close / state.equity for t, p in state.positions.items()}
    assert max(weights.values()) <= 0.101
    assert sum(w for t, w in weights.items() if int(t[1:]) < 10) <= 0.301
    assert state.cash >= 0


# ---------- accounts on real data ----------
@pytest.fixture(scope="module")
def data():
    market = load_raw()
    for name in ("ohlcv", "index", "vix"):
        market[name] = market[name][market[name]["Date"] <= "2026-09-23"]
    nifty = {str(d.date()): c for d, c in market["index"][["Date", "Close"]].itertuples(index=False)}
    return market, to_sessions(scored_days(market, since="2026-01-01", model=load_model())), nifty


def until(sessions, date):
    return {d: b for d, b in sessions.items() if d <= date}


def result(accounts, account):
    found = accounts.get(account)
    return found["days"], found["trades"], found["next_orders"]


def test_replay_adds_up(data, tmp_path):
    _, sessions, nifty = data
    accounts = Accounts(tmp_path / "a.db")
    found = accounts.get(accounts.create("r", "replay", 1_000_000, sessions, nifty, start="2026-01-01"))
    cash = 1_000_000.0
    for t in found["trades"]:
        cash += (-1 if t["side"] == "BUY" else 1) * t["shares"] * t["price"] - t["fees"]
    assert cash == pytest.approx(found["days"][-1]["cash"], abs=0.05)
    held_value = sum(h[1] * h[4] for h in found["days"][-1]["holdings"])
    assert found["summary"]["value"] == pytest.approx(cash + held_value, abs=1)
    unrealised = sum(h[5] for h in found["days"][-1]["holdings"])
    realised = sum(t["profit"] for t in found["trades"] if t["profit"] is not None)
    assert found["summary"]["profit"] == pytest.approx(realised + unrealised, abs=1)


def test_switched_off_for_weeks_gives_the_same_result_as_running_daily(data, tmp_path):
    _, sessions, nifty = data
    morning = datetime(2026, 6, 1, 8, 0, tzinfo=IST)
    paths = {"daily": tmp_path / "d.db", "gaps": tmp_path / "g.db"}
    start = until(sessions, "2026-05-31")
    ids = {k: Accounts(p).create("x", "live", 500_000, start, nifty, now=morning) for k, p in paths.items()}

    for date in [d for d in sessions if d >= "2026-06-01"]:
        Accounts(paths["daily"]).advance(until(sessions, date), nifty)     # reopened from disk each day
    for date in ("2026-07-15", "2026-07-15", "2026-09-23"):                 # off for weeks; one repeat
        Accounts(paths["gaps"]).advance(until(sessions, date), nifty)

    daily, gaps = (result(Accounts(paths[k]), ids[k]) for k in ("daily", "gaps"))
    assert daily == gaps and len(daily[0]) > 70 and daily[1]


def test_trades_do_not_change_when_future_data_is_removed(data, tmp_path):
    """Fails if predictions, features or trades can see beyond the day itself."""
    market, sessions, nifty = data
    cutoff = "2026-05-15"
    past = {k: v[v["Date"] <= cutoff] if "Date" in v else v for k, v in market.items()}
    past_sessions = to_sessions(scored_days(past, since="2026-01-01", model=load_model()))
    accounts = Accounts(tmp_path / "f.db")
    a, b = (accounts.get(accounts.create("x", "replay", 1e6, s, nifty, start="2026-01-01"))
            for s in (sessions, past_sessions))
    assert [t for t in a["trades"] if t["date"] <= cutoff] == b["trades"]
    assert [d for d in a["days"] if d["date"] <= cutoff] == b["days"]


def test_a_failed_update_leaves_the_account_untouched(data, tmp_path):
    _, sessions, nifty = data
    accounts = Accounts(tmp_path / "e.db")
    account = accounts.create("x", "live", 1e6, until(sessions, "2026-05-29"), nifty,
                              now=datetime(2026, 5, 30, 12, tzinfo=IST))
    before = result(accounts, account)
    broken = {**until(sessions, "2026-06-02"), "2026-06-03": {"TCS.NS": None}}
    with pytest.raises(Exception):
        accounts.advance(broken, nifty)
    assert result(accounts, account) == before


@pytest.mark.parametrize("now,expected", [
    ("2026-09-24 08:00", "2026-09-23"),   # before the open: yesterday's signals fill today
    ("2026-09-24 11:00", "2026-09-24"),   # market already open: wait for today's close
    ("2026-09-26 11:00", "2026-09-26"),   # Saturday, but Friday's prices are missing: wait
    ("2026-09-20 11:00", "2026-09-18"),   # Sunday with up-to-date prices
])
def test_live_account_never_trades_at_a_price_already_known(now, expected):
    sessions = {"2026-09-18": {}} if now < "2026-09-21" else {"2026-09-22": {}, "2026-09-23": {}}
    assert live_start(datetime.fromisoformat(now).replace(tzinfo=IST), sessions) == expected


def test_replay_cannot_start_in_the_training_period(data, tmp_path):
    _, sessions, nifty = data
    with pytest.raises(ValueError):
        Accounts(tmp_path / "t.db").create("x", "replay", 1e6, sessions, nifty, start="2022-01-03")


def test_newest_session_waits_for_missing_stocks():
    a, b = {"A": bar(), "B": bar()}, {"A": bar()}
    assert list(settled({"d1": a, "d2": b})) == ["d1"]
    assert list(settled({"d1": a, "d2": b, "d3": b})) == ["d1", "d2", "d3"]
