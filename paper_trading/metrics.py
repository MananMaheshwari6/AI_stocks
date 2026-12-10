"""Summary numbers for an equity curve and its trades."""

import numpy as np

DAYS_PER_YEAR = 252
MIN_DAYS_FOR_SHARPE = 60     # with fewer days the ratio is mostly noise


def max_drawdown(values) -> float:
    """Largest fall from a previous high, as a negative share."""
    v = np.asarray(values, dtype=float)
    return float((v / np.maximum.accumulate(v) - 1).min()) if len(v) else 0.0


def sharpe(values) -> float | None:
    """Yearly return per unit of risk, with no interest earned on idle cash."""
    v = np.asarray(values, dtype=float)
    if len(v) <= MIN_DAYS_FOR_SHARPE:
        return None
    r = v[1:] / v[:-1] - 1
    return float(r.mean() / r.std() * np.sqrt(DAYS_PER_YEAR)) if r.std() > 0 else None


def all_stocks_return(bars: dict) -> float:
    """
    One-day return of holding every stock in equal parts.

    The fair yardstick for replays: we only have today's NIFTY 50 members, which
    are past winners, so ANY strategy on them tends to beat the real index.
    """
    moves = [b.close / b.base - 1 for b in bars.values() if b.base]
    return float(np.mean(moves)) if moves else 0.0


def summarise(capital: float, equity: list[float], invested: list[float], trades: list[dict]) -> dict:
    final = equity[-1] if equity else capital
    closed = [t["profit"] for t in trades if t["side"] == "SELL"]
    return {
        "value": final, "profit": final - capital, "return": final / capital - 1,
        "max_drawdown": max_drawdown([capital, *equity]), "sharpe": sharpe([capital, *equity]),
        "closed_trades": len(closed),
        "hit_rate": sum(p > 0 for p in closed) / len(closed) if closed else None,
        "fees": sum(t["fees"] for t in trades),
        "average_invested": float(np.mean(invested)) if invested else 0.0,
    }
