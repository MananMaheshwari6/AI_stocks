# Decision layer

Turns the market model's call and the news into one final BUY, HOLD or SELL.

| Market model | News | Final |
|---|---|---|
| BUY | clearly bad (score -0.5 or lower) | HOLD |
| SELL | clearly good (+0.5 or higher) | HOLD |
| anything else | anything, or none | same as the market model |

The news score is the average for that company's headlines, without plain lists
("Stocks to watch: ..."). News counts if it was published after the previous
open and we had it before the next one (9:15 IST).

## Did it help on past data? No.

January 2024 to March 2026, 27,651 calls (`evaluate.py`, `reports/decision_layer/history.json`):

| | Market model | With news |
|---|---|---|
| Right answers | 39.6% | 39.0% |
| Return of the paper-trading agent | -6.8% | -6.8% |

The drop in accuracy is small but larger than chance (95% range -0.9 to -0.5
points). Cancelling turns a call into HOLD, and these stocks usually did move: the
1,212 changed calls were right 37% of the time before and 22% after. The rule and
its cut-off were fixed before this test and were not changed after it.

The old headlines have no time of day, so the live test is fairer:

- `diary.py` saves every day's calls before the open and never changes them
  afterwards. "How good is it?" on the website marks them 5 sessions later.
- The simulator can start two live runs that differ only in using the news.
