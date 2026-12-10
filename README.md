# AI-powered stock prediction for the NIFTY 50

B.Tech CSE major project, team CSE27-333. It predicts BUY, HOLD or SELL for each
NIFTY 50 stock over the next 5 trading days, and shows the confidence and the
reasons on a website. It is a learning project: no real money, no profit claims.

## Folders

| Folder | What it holds | Status |
|---|---|---|
| `market_model/` | Price data, features, training, live prediction | Working |
| `market_model/research/` | Experiments that did not make it into the product | v2 documented |
| `news_model/` | News tagging and per-company sentiment (NLP) | Done |
| `decision_layer/` | Final call: the market model, with news as a safety check; prediction diary | Live test running |
| `paper_trading/` | The simulator: trading rules, saved accounts | Working |
| `backend/` | Python API that serves predictions | Working |
| `website/` | Next.js website | Working |
| `models/` | Frozen model versions, never edited | `market_v1`, `news_v1` |
| `data/raw`, `data/processed` | Training snapshot, and features built from it | |
| `reports/` | Charts and result tables | |
| `tests/` | Automatic checks, including "no feature can see the future" | |

## Run the website

Needs Python and Node.js. Run these from this folder. Once:

```
pip install -r requirements.txt
```

Then, every time:

```
python run.py
```

It starts the API and the website and opens http://localhost:3000. The first
start downloads about 10 years of prices, which takes a minute. Ctrl+C stops it.

News needs one more setup: the packages in `news_model/requirements.txt` in a
`.venv` folder and the model weights in `models/news_v1`. Then
`python -m news_model.schedule install` makes Windows collect news every 30 minutes.
Without it, the rest of the website still works.

To work on the website code, run `python -m uvicorn backend.main:app --port 8000`
here and `npm run dev` in `website/` instead.

## Simulator

The agent trades real prices with virtual money. A **live run** goes forward from
today and is saved in `data/simulator/simulator.db` after every session. If the
program is off for days or weeks, it catches up at the next start, with the same
result as if it had been on. A **replay** shows the same agent from any date since
January 2024.

"Compare with and without news" starts two live runs with the same money and
rules, where only one follows the final call. The gap between them is what news
adds. News that nobody collected while the laptop was off is missing for good.

Replay from 1 January 2024 to 9 December 2026, after charges:

| | Return | Biggest fall |
|---|---|---|
| Agent using market model v1 | +14.7% | 14.4% |
| NIFTY 50, without dividends | +19.4% | 15.8% |
| All 50 stocks in equal parts | +47.4% | 16.4% |

The agent does not beat the index yet. Its rules were chosen on 2019-2023 only
(`python -m paper_trading.choose_rules`) and were not adjusted afterwards. The
last row is high because today's NIFTY 50 members are past winners.

## Other commands

Run these from this folder.

| Command | What it does |
|---|---|
| `python -m market_model.predict RELIANCE` | Prediction for one stock in the terminal |
| `python -m pytest` | Run all tests |
| `python -m market_model.features`, then `.labeling`, then `.train_v1` | Rebuild the training data and model |
| `python -m market_model.report_v1` | Diagnostics and SHAP charts |
| `python -m market_model.research.experiments` | Walk-forward comparison of candidate models |

## Results so far (2024 to September 2026, not used in training)

| | Accuracy | Macro-F1 | MCC |
|---|---|---|---|
| Market model v1 | 39.9% | 0.392 | 0.098 |
| Always BUY | 36.2% | 0.177 | 0.000 |

When the price did move, v1 got the direction right 51.7% of the time, against
51.4% for always saying "up". It predicts how much stocks move, not which way.
Its confidence is reliable: calls made with about 47% confidence were right 47%
of the time.
