"""
The paper-trading engine: virtual money, real prices, no brokerage.

`step()` processes ONE trading session in the order things happen in reality:
  1. at the open, carry out the orders decided after the previous close
  2. during the day, sell any holding whose price falls to its stop-loss
  3. at the close, value the portfolio
  4. after the close, read the new predictions and decide orders for next time

It receives only that session's prices and predictions, so it cannot see the
future. Replays and live accounts both run through this same function.
"""

from dataclasses import asdict, dataclass, field


FAKE_CRASH = 0.8


@dataclass(frozen=True)
class Rules:
    """Defaults for entry, stop and holding were chosen in choose_rules.py on 2019-2023 data."""
    min_edge: float = 0.10          # buy only if P(BUY) - P(SELL) is at least this
    stop_atr: float = 3.0          # stop-loss distance in daily ranges (ATR); 0 = use stop_fixed
    stop_fixed: float = 0.02
    hold_days: int = 5             # the model predicts 5 trading days ahead
    extend_while_buy: bool = True   # at hold_days, keep the stock if the signal is still BUY
    max_weight: float = 0.10       # of the portfolio, per stock
    max_sector_weight: float = 0.30
    calm_atr: float = 0.02         # stocks with a bigger daily range get a smaller position
    cost_per_side: float = 0.0015  # securities tax 0.10%, other charges 0.02%, slippage 0.03%


@dataclass
class Bar:
    """One stock on one session. Probabilities are known only after the close."""
    open: float
    low: float
    close: float
    signal: str
    p_buy: float
    p_sell: float
    atr: float                     # typical daily range as a share of price
    sector: str
    last_close: float | None = None   # previous session's close, as quoted today

    @property
    def base(self) -> float | None:
        """
        What today's prices should be compared with: normally last_close.

        A NIFTY 50 stock opening 20% lower is almost always a split or demerger
        Yahoo has not adjusted for yet (it did this to TRENT and TMPV), so the
        open is used instead. A real overnight crash that big would be missed.
        """
        if self.last_close and self.open < FAKE_CRASH * self.last_close:
            return self.open
        return self.last_close


@dataclass
class Position:
    ticker: str
    sector: str
    shares: float
    entry_price: float
    entry_date: str
    cost: float                    # rupees paid, including charges
    stop_price: float
    days_held: int = 0
    close: float = 0.0


@dataclass
class State:
    """Everything needed to continue later; saved to disk after every session."""
    cash: float
    positions: dict[str, Position] = field(default_factory=dict)
    buys: list[dict] = field(default_factory=list)     # {"ticker", "weight", "stop", "why"}
    sells: dict[str, str] = field(default_factory=dict)   # ticker -> why
    last_session: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "State":
        return cls(**{**d, "positions": {t: Position(**p) for t, p in d["positions"].items()}})

    @property
    def equity(self) -> float:
        return self.cash + sum(p.shares * p.close for p in self.positions.values())


def step(state: State, date: str, bars: dict[str, Bar], rules: Rules) -> list[dict]:
    """Advance `state` by one session and return the trades made."""
    trades = []
    _apply_corporate_actions(state, bars)
    for ticker in list(state.sells):
        if ticker in bars:                             # no price today: try again next session
            trades.append(_sell(state, ticker, date, bars[ticker].open, state.sells.pop(ticker), rules))
    for order in state.buys:                           # a buy that cannot be filled today is dropped
        if order["ticker"] in bars:
            trade = _buy(state, order, date, bars[order["ticker"]], rules)
            if trade:
                trades.append(trade)
    state.buys = []

    for ticker in list(state.positions):
        bar, held = bars.get(ticker), state.positions[ticker]
        if bar is None:
            continue
        if bar.low <= held.stop_price:
            # If the price opened below the stop, the open is the best price available
            price = min(bar.open, held.stop_price)
            trades.append(_sell(state, ticker, date, price, "Stop-loss hit", rules))
        else:
            held.close = bar.close
            held.days_held += 1

    _decide(state, bars, rules)
    state.last_session = date
    return trades


def redecide(state: State, bars: dict[str, Bar], rules: Rules):
    """
    Replace the orders decided after the last close, because news arrived before the next open.

    `bars` is the session `state` ended on. Sales still waiting from earlier
    days, for stocks without a price, are kept.
    """
    state.buys = []
    state.sells = {t: why for t, why in state.sells.items() if t not in bars}
    _decide(state, bars, rules)


def _apply_corporate_actions(state: State, bars: dict[str, Bar]):
    """
    After a split or dividend, Yahoo restates past prices. Compare the close we
    saved with the same day's close as quoted now, and convert the holding so
    its value does not jump. A dividend is thereby reinvested.
    """
    for ticker, held in state.positions.items():
        bar = bars.get(ticker)
        if bar is None or not bar.last_close or not held.close:
            continue
        factor = bar.last_close / held.close
        if abs(factor - 1) > 1e-6:
            held.shares /= factor
            held.entry_price *= factor
            held.stop_price *= factor
            held.close *= factor
        if bar.base != bar.last_close:                 # unadjusted split or demerger
            factor = bar.open / bar.last_close
            held.shares /= factor
            held.entry_price *= factor
            held.stop_price *= factor
            held.close *= factor


def _buy(state: State, order: dict, date: str, bar: Bar, rules: Rules) -> dict | None:
    if order["ticker"] in state.positions:
        return None
    budget = min(order["weight"] * state.equity, state.cash)
    shares = int(budget / (bar.open * (1 + rules.cost_per_side)))
    if shares < 1:
        return None
    fees = shares * bar.open * rules.cost_per_side
    cost = shares * bar.open + fees
    state.cash -= cost
    state.positions[order["ticker"]] = Position(
        ticker=order["ticker"], sector=bar.sector, shares=shares, entry_price=bar.open, entry_date=date,
        cost=cost, stop_price=bar.open * (1 - order["stop"]), close=bar.open)
    return {"date": date, "ticker": order["ticker"], "side": "BUY", "shares": shares, "price": bar.open,
            "fees": fees, "profit": None, "why": order["why"]}


def _sell(state: State, ticker: str, date: str, price: float, why: str, rules: Rules) -> dict:
    held = state.positions.pop(ticker)
    state.sells.pop(ticker, None)
    fees = held.shares * price * rules.cost_per_side
    received = held.shares * price - fees
    state.cash += received
    return {"date": date, "ticker": ticker, "side": "SELL", "shares": held.shares, "price": price,
            "fees": fees, "profit": received - held.cost, "why": why}


def _decide(state: State, bars: dict[str, Bar], rules: Rules):
    """Orders for the next open, from what is known after today's close."""
    for ticker, held in state.positions.items():
        bar = bars.get(ticker)
        if bar is None or ticker in state.sells:
            continue
        if bar.signal == "SELL":
            state.sells[ticker] = "Model now says SELL"
        elif held.days_held >= rules.hold_days and not (rules.extend_while_buy and bar.signal == "BUY"):
            state.sells[ticker] = f"Held for {held.days_held} days"

    equity = state.equity
    staying = [p for t, p in state.positions.items() if t not in state.sells]
    sector_weight: dict[str, float] = {}
    for p in staying:
        sector_weight[p.sector] = sector_weight.get(p.sector, 0) + p.shares * p.close / equity
    free = 1 - sum(sector_weight.values())

    wanted = [(b.p_buy - b.p_sell, t, b) for t, b in bars.items()
              if b.signal == "BUY" and b.p_buy - b.p_sell >= rules.min_edge and t not in state.positions]
    for edge, ticker, bar in sorted(wanted, key=lambda w: (-w[0], w[1])):
        weight = rules.max_weight * min(1.0, rules.calm_atr / bar.atr) if bar.atr > 0 else 0.0
        used = sector_weight.get(bar.sector, 0)
        weight = min(weight, rules.max_sector_weight - used, free)
        if weight < 0.01:                              # too small to be worth the charges
            continue
        sector_weight[bar.sector] = used + weight
        free -= weight
        stop = rules.stop_atr * bar.atr if rules.stop_atr else rules.stop_fixed
        state.buys.append({"ticker": ticker, "weight": weight, "stop": stop,
                           "why": f"BUY {bar.p_buy:.0%} vs SELL {bar.p_sell:.0%}"})
