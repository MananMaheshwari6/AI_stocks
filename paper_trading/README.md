# Paper trading

Virtual money only, no brokerage. How the files fit together:

| File | Job |
|---|---|
| `sessions.py` | Turns prices and predictions into one set of bars per trading day |
| `engine.py` | Trading rules; processes one day at a time |
| `accounts.py` | Saves live runs and replays, and catches up missed days |
| `metrics.py` | Returns, biggest fall, hit rate |
| `choose_rules.py` | How the default rules were chosen, on 2019-2023 only |

The engine only reads a signal and two probabilities per stock. To trade on the
combined market and news decision later, change `sessions.py`, not the engine.

Rule: a decision made after the close trades at the next open.
