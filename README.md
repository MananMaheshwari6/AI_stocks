# AI-powered stock prediction for the NIFTY 50

B.Tech CSE major project, team CSE27-333. It predicts BUY, HOLD or SELL for each
NIFTY 50 stock over the next 5 trading days, and shows the confidence and the
reasons on a website. It is a learning project: no real money, no profit claims.

## Folders

| Folder | What it holds | Status |
|---|---|---|
| `market_model/` | Price data, features, training, live prediction | Working |
| `market_model/research/` | Experiments that did not make it into the product | v2 documented |
| `news_model/` | News collection and sentiment (NLP) | Planned |
| `decision_layer/` | Combines both models, then applies risk rules | Planned |
| `paper_trading/` | Simulated trades and portfolio | Planned |
| `backend/` | Python API that serves predictions | Working |
| `website/` | Next.js website | Working |
| `models/` | Frozen model versions, never edited | `market_v1` |
| `data/raw`, `data/processed` | Training snapshot, and features built from it | |
| `reports/` | Charts and result tables | |
| `tests/` | Automatic checks, including "no feature can see the future" | |

## Run the website

Once, from this folder:

```
pip install -r requirements.txt
cd website
npm install
```

Then use two terminals. First, from this folder, the API. The first start
downloads about 10 years of prices, which takes a minute:

```
python -m uvicorn backend.main:app --port 8000
```

Second, from `website/`, then open http://localhost:3000:

```
npm run dev
```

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
