"""
Choose the agent's default rules, using 2019-2023 ONLY.

Each year is traded on predictions from a v1-style model trained on the years
before it. The rules with the best average Sharpe ratio become the defaults in
engine.py; the 2024+ replay plays no part in the choice.

Usage:
    python -m paper_trading.choose_rules
"""

from itertools import product

import pandas as pd

from market_model import config
from market_model.features import load_raw
from market_model.predict import P_COLS
from market_model.research.experiments import CANDIDATES, FOLD_YEARS, GAP, average_proba, dataset
from paper_trading.engine import Rules, State, step
from paper_trading.metrics import all_stocks_return, sharpe, summarise
from paper_trading.sessions import to_sessions

CAPITAL = 1_000_000
GRID = [dict(min_edge=e, stop_atr=s, extend_while_buy=x)
        for e, s, x in product([0.0, 0.05, 0.10], [0.0, 3.0], [False, True])]


def run(sessions: dict, rules: Rules, capital: float = CAPITAL) -> dict:
    state, equity, invested, trades = State(cash=capital), [], [], []
    for date, bars in sessions.items():
        trades += step(state, date, bars, rules)
        equity.append(state.equity)
        invested.append(1 - state.cash / state.equity)
    return summarise(capital, equity, invested, trades)


def main():
    raw = load_raw()
    df = dataset(raw).sort_values(["ticker", "Date"])
    df["last_close"] = df.groupby("ticker")["Close"].shift()
    df = df[df["Date"] < config.TEST_START]
    nifty = raw["index"].set_index("Date")["Close"]

    years, benchmark = {}, []
    for year in FOLD_YEARS:
        train = df[(df["Date"] <= pd.Timestamp(year=year, month=1, day=1) - GAP) & df["y"].notna()]
        test = df[df["Date"].dt.year == year].copy()
        features, models = CANDIDATES["v1 (baseline)"](train)
        proba = average_proba(models, test[features])
        test[P_COLS] = proba
        test["signal"] = [config.CLASS_NAMES[k] for k in proba.argmax(1)]
        years[year] = to_sessions(test, min_stocks=40)
        n = nifty[nifty.index.year == year]
        equal = (1 + pd.Series([all_stocks_return(b) for b in years[year].values()])).cumprod()
        benchmark.append({"nifty_return": n.iloc[-1] / n.iloc[0] - 1, "nifty_sharpe": sharpe(n),
                          "all_stocks_return": equal.iloc[-1] - 1, "all_stocks_sharpe": sharpe(equal)})

    rows = []
    for choice in GRID:
        results = pd.DataFrame([run(s, Rules(**choice)) for s in years.values()])
        rows.append({**choice, **results[["return", "sharpe", "max_drawdown", "hit_rate", "closed_trades",
                                          "average_invested"]].mean().to_dict(),
                     "worst_year": results["return"].min()})
    table = pd.DataFrame(rows).sort_values("sharpe", ascending=False)
    out = config.REPORTS / "paper_trading"
    out.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(out / "rule_choice_2019_2023.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"{len(GRID)} rule sets, average per year over 2019-2023:")
    print(table.round(3).to_string(index=False))
    print("Without any model:", pd.DataFrame(benchmark).mean().round(3).to_dict())


if __name__ == "__main__":
    main()
